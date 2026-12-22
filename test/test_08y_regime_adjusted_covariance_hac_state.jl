#=
The checks of this subject are split over the files `test_08y_regime_adjusted_covariance*.jl`, so that each file of the
suite runs in about the same time. This file holds one part of them.

`RegimeAdjustedExpWeightedCovariance` answers the verbs its Choice Surface promises.

The type entered the library with a docstring that stated the mathematics and no code behind it.
Issue #637 held that gap: `cov` and `cor` reached the covariance surface's own fallback, which
reads `cor`, which reads `cov` back through `StatsBase`'s generic method, so a caller met a
`StackOverflowError` rather than a matrix.

The recursion is a port of the oracle, so this file is checked against the oracle
itself. `ORACLE_X` and the five matrices below were measured by fitting the oracle
on that fixture, one matrix per configuration, and pasted here as literals.

`oracle_estimator` names three keywords of the oracle: it clamps the multiplier to
`(0.7, 1.6)`, it assumes centred returns, and its numerical floor is `1e-12`. Since #1383 the
clamp and the floor are this estimator's defaults too, and only the centring differs. Every
other keyword is the same value on both sides.

Three of the five multipliers land inside the clamp and two are clamped at its upper bound, so
the file covers both the free and the clamped branch of the read-out.

The remaining testsets pin what the oracle cannot: that an incremental fit is exact, that the
two masks blank what they should, that the state answers the same as the sample, and that the
estimator refuses what it cannot fit.
=#
using Test, PortfolioOptimisers, Statistics, LinearAlgebra, StableRNGs
include(joinpath(@__DIR__, "parity_harness.jl"))

const PO = PortfolioOptimisers

# ---------------------------------------------------------------------- the oracle

const ORACLE_X = [0.000684 0.027195 0.024494;
                  -0.010206 -0.005959 -0.010548;
                  0.011395 -0.001121 0.014938;
                  -0.036946 0.031331 -0.001929;
                  0.013608 -0.002731 -0.007582;
                  0.009262 0.01649 -0.004051;
                  -0.003056 0.013714 -0.017407;
                  -0.030288 0.0079 -0.013411;
                  -0.038407 -0.016281 -0.009352;
                  -0.023864 -0.029849 0.000733;
                  0.017945 -0.004663 -0.014872;
                  0.0077 0.014345 -0.006;
                  0.01525 0.029201 -0.005795;
                  -0.022778 0.009734 0.006931;
                  0.030766 -0.035969 -0.018525;
                  -0.023468 -0.048552 0.003541]

# Regime multiplier 1.2740841202371018, inside the clamp.
const ORACLE_DEFAULTS = [0.0008286145038843979 0.00011937441370453566 -0.00011402629309657688;
                         0.00011937441370453566 0.0011164047529160048 7.572490331233897e-05;
                         -0.00011402629309657688 7.572490331233897e-05 0.00020053608580165147]

# Regime multiplier 1.6, clamped at the upper bound.
const ORACLE_MAHALANOBIS_LOG = [0.001306761378765317 0.00018825868085891418 -0.00017982446032970844;
                                0.00018825868085891418 0.001760619211155158 0.00011942149044630743;
                                -0.00017982446032970844 0.00011942149044630743 0.00031625419389343155]

# Regime multiplier 1.3987183096485487, inside the clamp.
const ORACLE_DIAGONAL_RMS_HAC = [0.0008438918293077341 0.0003828363302475186 0.00014001860000328257;
                                 0.0003828363302475186 0.0017820486339804973 0.00010212233277476012;
                                 0.00014001860000328257 0.00010212233277476012 0.0002920779009959671]

# Regime multiplier 1.0183628958663742, inside the clamp.
const ORACLE_SEPARATE_CORR = [0.0005293726014233321 0.00011202774816653493 8.601801777603576e-05;
                              0.00011202774816653493 0.0007132316481573059 7.834237598024428e-05;
                              8.601801777603576e-05 7.834237598024428e-05 0.00012811543718148962]

# Regime multiplier 1.206989861102959, inside the clamp.
const ORACLE_UNCENTRED = [0.000801971157898267 8.962017349379358e-05 -0.00014077995961418242;
                          8.962017349379358e-05 0.0010776296766476458 4.272920057362547e-05;
                          -0.00014077995961418242 4.272920057362547e-05 0.00016979430933553749]

function oracle_estimator(; kwargs...)
    return RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                               regime_decay = exp2(-2 / inv(log2(inv(0.9)))),
                                               regime_min_obs = 2,
                                               regime_lohi_mult = (0.7, 1.6),
                                               centring = PreCentred(), min_val = 1e-12,
                                               debias = nothing, kwargs...)
end

#=
Issues #2928 and #2929. The estimator holds a second state for its lagged products, and the report
reads it. The regime statistic reads the state with no lags, so the multiplier does not take an
autocorrelation as a regime. Each lagged product is damped by the root of the decay for each
deviation of its asset since, so the state is `Y'BY` with the Bartlett matrix `B`, which is
positive semidefinite. The state holds its products undivided, and one weight divides the report,
because a division of each term by its own factor breaks that form (ADR 0190).
=#
# The deviations of each row as the fold takes them, with zero where an asset gives none.
function hac_deviations(X, lam, centring)
    c = PO.EstimatedCentring() === centring
    U, V = zeros(size(X)), falses(size(X))
    for i in axes(X, 2)
        num, n = 0.0, 0
        for t in axes(X, 1)
            x = X[t, i]
            if !(isfinite(x))
                continue
            end
            if !c || n > 0
                U[t, i] = c ? x - num / (1 - lam^n) : x
                V[t, i] = true
            end
            num = lam * num + (1 - lam) * x
            n += 1
        end
    end
    return U, V
end
# `(1 - λ) Y'BY`, with `Y` the deviations scaled by the root of their weights.
function hac_form(Z, V, lam, L)
    T = size(Z, 1)
    Y = [V[t, i] ? Z[t, i] * lam^(count(view(V, (t + 1):T, i)) / 2) : 0.0
         for t in 1:T, i in axes(Z, 2)]
    B = [max(1 - abs(s - t) / (L + 1), 0.0) for s in 1:T, t in 1:T]
    return (1 - lam) .* (transpose(Y) * B * Y)
end
# An AR(1) panel with one factor.
function ar_panel(rng, T, N, phi)
    b = range(0.5, 0.9; length = N)
    q = sqrt(1 - phi^2)
    f, e, X = 0.0, zeros(N), zeros(T, N)
    for t in 1:T
        f = phi * f + q * randn(rng)
        e .= phi .* e .+ q .* randn(rng, N)
        X[t, :] .= b .* f .+ e .* sqrt.(1 .- b .^ 2)
    end
    return X
end

@testset "the HAC state is the full quadratic form at each prefix" begin
    rng = StableRNG(2929)
    X = 0.01 .* ar_panel(rng, 40, 4, -0.3) .+ 0.002
    Xh = copy(X)
    Xh[rand(rng, 40, 4) .< 0.2] .= NaN
    lam, lamc = 2.0^(-1 / 5), 2.0^(-1 / 8)
    # On complete data the form holds under each holiday rule. With holidays it holds under the
    # rule that is a congruence.
    for centring in (EstimatedCentring(), PreCentred()), L in (1, 3),
        (Y, holiday) in ((X, nothing), (X, ScaleHolidayPairs()), (Xh, ScaleHolidayPairs()))

        U, V = hac_deviations(Y, lam, centring)
        kw = (; decay = lam, min_obs = 1, hac_lags = L, centring, regime_method = nothing)
        errs = zeros(4)
        far(a, b) = norm(a - b) / max(norm(b), eps())
        one_decay = RegimeAdjustedExpWeightedCovariance(; kw..., holiday)
        PO.regime_adjusted_covariance_pass!(one_decay, Y, 1, nothing, nothing) do t, c
            S = hac_form(U[1:t, :], V[1:t, :], lam, L)
            errs[1] = max(errs[1], far(c.hac.total, S))
            return nothing
        end
        PO.regime_adjusted_variance_pass!(RegimeAdjustedExpWeightedVariance(; kw...), Y, 1,
                                          nothing, nothing) do t, c
            S = hac_form(U[1:t, :], V[1:t, :], lam, L)
            errs[2] = max(errs[2], far(c.hac.total, diag(S)))
            return nothing
        end
        # The separate path standardises each deviation by its own plain volatility, once.
        separate = RegimeAdjustedExpWeightedCovariance(; kw..., holiday, cor_decay = lamc)
        Z = zeros(size(U))
        lag = PO.centring_lag(centring)
        PO.regime_adjusted_covariance_pass!(separate, Y, 1, nothing, nothing) do t, c
            for i in findall(V[t, :])
                Z[t, i] = U[t, i] / sqrt(c.variance[i] / (1 - lam^(c.obs_count[i] - lag)))
            end
            S = hac_form(U[1:t, :], V[1:t, :], lam, L)
            errs[3] = max(errs[3], far(c.hac_variance.total, diag(S)))
            errs[4] = max(errs[4],
                          far(c.hac.total, hac_form(Z[1:t, :], V[1:t, :], lamc, L)))
            return nothing
        end
        @test all(<(1e-12), errs)
    end
end

@testset "the weight of the HAC state is the expected sum on returns with no autocorrelation" begin
    # The state is a quadratic form `x'Mx` in the returns of one asset, and its expectation on
    # independent returns of variance one is `tr(M)`, whatever the mean, where each row of `M`
    # sums to zero. `M` comes from the fold by polarisation on unit returns.
    lam, K = 2.0^(-1 / 5), 12
    E = Matrix(1.0I, K, K)
    for centring in (EstimatedCentring(), PreCentred()), L in (1, 2, 5),
        gap in (Int[], [4, 5, 9])

        ce = RegimeAdjustedExpWeightedVariance(; decay = lam, hac_lags = L, min_obs = 1,
                                               regime_method = nothing, centring)
        function state(x)
            y = reshape(copy(x), :, 1)
            y[gap, 1] .= NaN
            return PO.regime_adjusted_variance_pass!(Returns(nothing), ce, y, 1, nothing,
                                                     nothing).hac
        end
        r = [state(E[:, i]).total[1] for i in 1:K]
        @test isapprox(sum(r[setdiff(1:K, gap)]), state(E[:, 1]).weight[1]; rtol = 1e-12)
        if centring === EstimatedCentring()
            @test abs(state(ones(K)).total[1]) < 1e-14
        end
    end
end

@testset "a HAC report on complete data is positive semidefinite with no repair" begin
    lo, hi, n = Inf, -Inf, 0
    for centring in (EstimatedCentring(), PreCentred(), ZeroStartCentring()),
        (hl, L) in ((2, 5), (5, 5), (5, 2), (40, 5)), cor_decay in (nothing, 2.0^(-1 / 10)),
        seed in 1:4

        X = ar_panel(StableRNG(seed), 60, 6, -0.6)
        ce = RegimeAdjustedExpWeightedCovariance(; decay = 2.0^(-1 / hl), cor_decay,
                                                 min_obs = 1, hac_lags = L, centring,
                                                 regime_method = nothing)
        PO.regime_adjusted_covariance_pass!(ce, X, 1, nothing, nothing) do t, c
            t < 3 && return nothing
            S = PO.regime_adjusted_covariance(c, ce; repair = false)
            l = eigvals(Symmetric(S))
            lo = min(lo, l[1] / l[end])
            hi = max(hi, -minimum(diag(S)))
            n += 1
            return nothing
        end
    end
    @test n == 3 * 4 * 2 * 4 * 58
    @test lo > -1e-13
    @test hi <= 0
end

@testset "the regime multiplier is the same with and without HAC lags" begin
    # The data have an autocorrelation, holidays, a late listing and a delisting.
    rng = StableRNG(2928)
    T, N = 90, 5
    X = 0.01 .* ar_panel(rng, T, N, 0.4)
    X[rand(rng, T, N) .< 0.05] .= NaN
    A = trues(T, N)
    A[1:20, 2] .= false
    A[70:end, 4] .= false
    methods = (PO.FirstMomentRegimeAdjusted(), PO.RootMeanSquaredAdjusted(),
               PO.LogRegimeAdjusted())
    kw = (; decay = 2.0^(-1 / 10), min_obs = 5, regime_min_obs = 1)
    targets = (DiagonalTarget(), PortfolioTarget(), MahalanobisTarget())
    for regime_method in methods
        ce(lags; m = regime_method) = RegimeAdjustedExpWeightedVariance(; kw...,
                                                                        regime_method = m,
                                                                        hac_lags = lags)
        a, b = (partial_fit!(ce(L), X; active_mask = A).cache for L in (nothing, 3))
        @test a.regime_state === b.regime_state && a.n_regime_obs == b.n_regime_obs > 0
        @test isequal(a.variance, b.variance)
        m2 = clamp(PO.regime_multiplier(regime_method, a.regime_state), 0.7, 1.6)^2
        off = var(ce(3; m = nothing), X; active_mask = A)
        @test isapprox(var(ce(3), X; active_mask = A)[:], m2 .* off[:]; rtol = 1e-13,
                       nans = true)
    end
    # Each target, each method and both paths, and then the other volatility rule, the other
    # centrings and the raw statistic one at a time, because each combination compiles.
    cases = [(; regime_target, regime_method, cor_decay)
             for regime_target in targets, regime_method in methods,
                 cor_decay in (nothing, 2.0^(-1 / 20))]
    extra = [(; cor_decay = 2.0^(-1 / 20), hac_vol = VolatilityBeforeUpdate()),
             (; centring = PreCentred()), (; centring = ZeroStartCentring()),
             (; debias = nothing), (; holiday = ScaleHolidayPairs())]
    for case in Iterators.flatten((cases, extra))
        cc(lags) = RegimeAdjustedExpWeightedCovariance(; kw..., case..., hac_lags = lags)
        a, b = (partial_fit!(cc(L), X; active_mask = A).cache for L in (nothing, 3))
        @test a.regime_state === b.regime_state
        @test a.n_regime_obs == b.n_regime_obs > 0
        @test isequal(a.covariance, b.covariance)
    end
end

@testset "the HAC report holds the variance of an autocorrelated sum" begin
    # AR(1) returns: the ratio of the Bartlett sum to the one-period variance is the known
    # `1 + 2 Σ (1 - j/6) φ^j`. The report was the plain variance before #2928, because the
    # multiplier took the ratio out again.
    N, L = 6, 5
    kw = (; decay = 2.0^(-1 / 40), centring = PreCentred(), debias = nothing,
          regime_method = PO.RootMeanSquaredAdjusted(), regime_lohi_mult = nothing,
          regime_decay = 2.0^(-1 / 40))
    for phi in (0.3, -0.3)
        X = ar_panel(StableRNG(1), 4000, N, phi)
        ratio = 1 + 2 * sum((1 - j / (L + 1)) * phi^j for j in 1:L)
        level(ce) = median(vec(mean(PO.variance_series(ce, X)[1000:end, :]; dims = 2)))
        report = level(RegimeAdjustedExpWeightedVariance(; kw..., hac_lags = L)) /
                 level(RegimeAdjustedExpWeightedVariance(; kw...))
        @test isapprox(report, ratio; rtol = 0.06)
        for regime_target in (DiagonalTarget(), PortfolioTarget(), MahalanobisTarget()),
            cor_decay in (nothing, 2.0^(-1 / 80))

            cc(; extra...) = RegimeAdjustedExpWeightedCovariance(; kw..., regime_target,
                                                                 cor_decay, extra...)
            @test isapprox(level(cc(; hac_lags = L)) / level(cc()), ratio; rtol = 0.06)
        end
    end
end

@testset "a HAC state folds a listing, a delisting and holidays" begin
    rng = StableRNG(29)
    T, N = 60, 4
    X = 0.01 .* ar_panel(rng, T, N, -0.4) .+ 0.001
    X[rand(rng, T, N) .< 0.1] .= NaN
    A = trues(T, N)
    A[1:15, 2] .= false
    A[25:34, 3] .= false
    A[50:end, 4] .= false
    for centring in (EstimatedCentring(), PreCentred()), cor_decay in (nothing, 0.95),
        holiday in (nothing, ScaleHolidayPairs()),
        hac_vol in (OwnVolatility(), VolatilityBeforeUpdate())

        ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay, min_obs = 3,
                                                 regime_min_obs = 2, hac_lags = 3, centring,
                                                 holiday, hac_vol)
        batch = cov(ce, X; active_mask = A)
        # One row at a time, and in three blocks.
        rows = foldl((e, t) -> partial_fit!(e, X[t, :]; active_mask = A[t, :]), 1:T;
                     init = ce)
        blocks = foldl((e, r) -> partial_fit!(e, X[r, :]; active_mask = A[r, :]),
                       (1:20, 21:41, 42:T); init = ce)
        @test isequal(cov(rows), batch) && isequal(cov(blocks), batch)
        # The delisted asset is gone from the report and from the state.
        @test all(isnan, batch[4, :]) && all(isfinite, batch[1:3, 1:3])
        for hac in filter(!isnothing, (rows.cache.hac, rows.cache.hac_variance))
            @test all(iszero, selectdim(hac.total, 1, 4))
            @test all(iszero, selectdim(hac.weight, 1, 4))
            @test all(b -> iszero(b[4]), hac.buffer)
        end
        # An asset that lists again starts from zero: its variance is the one of its later rows.
        alone = cov(RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay,
                                                        min_obs = 3, hac_lags = 3, centring,
                                                        holiday, hac_vol,
                                                        regime_method = nothing),
                    X[35:end, 3:3])
        off = cov(RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay, min_obs = 3,
                                                      hac_lags = 3, centring, holiday,
                                                      hac_vol, regime_method = nothing), X;
                  active_mask = A)
        @test isapprox(off[3, 3], alone[1, 1]; rtol = 1e-12)
    end
    # With a holiday rule of `nothing`, a pair ages on its common observations, and each lagged
    # return is damped by the count of the later deviations of its own asset.
    lam, L = 0.9, 2
    U, V = hac_deviations(X, lam, PreCentred())
    S, W = zeros(N, N), zeros(N, N)
    for t in 1:T, i in 1:N, j in 1:N
        V[t, i] && V[t, j] || continue
        q = U[t, i] * U[t, j]
        for l in 1:min(L, t - 1)
            di, dj = (count(view(V, (t - l + 1):t, a)) for a in (i, j))
            q += (1 - l / (L + 1)) * (lam^(dj / 2) * U[t, i] * U[t - l, j] +
                                      lam^(di / 2) * U[t - l, i] * U[t, j])
        end
        S[i, j] = lam * S[i, j] + (1 - lam) * q
        W[i, j] = lam * W[i, j] + (1 - lam)
    end
    ce = RegimeAdjustedExpWeightedCovariance(; decay = lam, min_obs = 1, hac_lags = L,
                                             centring = PreCentred(),
                                             regime_method = nothing)
    c = partial_fit!(ce, X).cache
    @test isapprox(c.hac.total, S; rtol = 1e-12) && isapprox(c.hac.weight, W; rtol = 1e-12)
end

@testset "VolatilityBeforeUpdate divides a row and its lags by the volatility before it" begin
    # The recursion by hand on a two-asset case of eight rows and two lags. The lagged rows are
    # damped by the root of `cor_decay` in the correlation, and by the root of `decay` in the
    # variance.
    k = (2 / 3, 1 / 3)
    function by_hand(X, lam, lamc, corrected)
        lagsum(t, r) = sum((k[l] * r^(l / 2) .* X[t - l, :] for l in 1:min(2, t - 1));
                           init = zeros(2))
        term(x, m) = x * transpose(x) + x * transpose(m) + m * transpose(x)
        v, Q = zeros(2), zeros(2, 2)
        for t in axes(X, 1)
            x = X[t, :]
            s = corrected ? v ./ max(1 - lam^(t - 1), eps()) : v
            is = [si > 1e-12 ? 1 / sqrt(si) : 0.0 for si in s]
            Q = lamc * Q + (1 - lamc) * term(is .* x, is .* lagsum(t, lamc))
            v = lam * v + (1 - lam) * diag(term(x, lagsum(t, lam)))
        end
        return v, Q
    end
    X = randn(StableRNG(1448), 8, 2) .* [0.02 0.01]
    rule(v; extra...) = RegimeAdjustedExpWeightedCovariance(; decay = 0.8, cor_decay = 0.9,
                                                            hac_lags = 2, hac_vol = v,
                                                            regime_method = nothing,
                                                            centring = PreCentred(),
                                                            min_obs = 1, extra...)
    for cor_vol in (BiasCorrectedVolatility(), nothing)
        c = partial_fit!(rule(VolatilityBeforeUpdate(); cor_vol), X).cache
        v, Q = by_hand(X, 0.8, 0.9, !isnothing(cor_vol))
        @test isapprox(c.hac_variance.total, v; rtol = 1e-13)
        @test isapprox(c.hac.total, Q; rtol = 1e-13)
    end
    # The default is the rule with one standardised value for each deviation.
    @test RegimeAdjustedExpWeightedCovariance().hac_vol === OwnVolatility()
    own, before = (cov(rule(v), X) for v in (OwnVolatility(), VolatilityBeforeUpdate()))
    @test !isapprox(own, before; rtol = 1e-3)
    # With no lags, or on the path with one decay, the rule changes nothing.
    for extra in ((; hac_lags = nothing), (; cor_decay = nothing))
        a, b = (cov(rule(v; extra...), X)
                for v in (OwnVolatility(), VolatilityBeforeUpdate()))
        @test isequal(a, b)
    end
    # The state of the rule can be indefinite, and the report repairs it.
    lo, repaired = Inf, Inf
    for seed in 1:10
        Y = ar_panel(StableRNG(seed), 25, 12, 0.0)
        ce = RegimeAdjustedExpWeightedCovariance(; decay = 2.0^(-1 / 10),
                                                 cor_decay = 2.0^(-1 / 20), hac_lags = 5,
                                                 hac_vol = VolatilityBeforeUpdate(),
                                                 regime_method = nothing, min_obs = 1)
        c = partial_fit!(ce, Y).cache
        lo = min(lo,
                 eigmin(Symmetric(PO.regime_adjusted_covariance(c, ce; repair = false))))
        repaired = min(repaired, eigmin(Symmetric(PO.regime_adjusted_covariance(c, ce))))
    end
    @test lo < -1e-3 && repaired > -1e-12
end

@testset "the HAC state keeps the number type of the data" begin
    X = Float32.(0.01 .* randn(StableRNG(5), 60, 3))
    kw = (; decay = 0.9f0, hac_lags = 2, min_val = 1.0f-12,
          regime_lohi_mult = (0.7f0, 1.6f0), min_obs = 5)
    for extra in ((;), (; cor_decay = 0.95f0),
                  (; cor_decay = 0.95f0, hac_vol = VolatilityBeforeUpdate()))
        ce = RegimeAdjustedExpWeightedCovariance(; kw..., extra...)
        c = partial_fit!(ce, X).cache
        @test eltype(c.hac.total) == eltype(c.hac.weight) == eltype(c.hac.k) == Float32
        @test isapprox(cov(ce, X), cov(ce, Float64.(X)); rtol = 1e-3)
    end
    ce = RegimeAdjustedExpWeightedVariance(; kw...)
    @test eltype(partial_fit!(ce, X).cache.hac.total) == Float32
end

#=
Issues #1548 and #1549, found by #1527. Under `EstimatedCentring()` the terms of the estimate
share their location, and the next deviation reads it too. `ExactDebias()` reads the law of the
estimate and the dependence of the deviation on it; `LawDebias()` reads the law alone (ADR 0190).
=#
# A debias rule that a caller writes, with no method of `debiases` of its own (#1875).
struct ProbeRegimeDebias <: PO.AbstractRegimeDebias end
@testset "under the estimated location the tables read the law of the shared deviations" begin
    # The estimate as the variance pass forms it: after K + 1 returns it is (1 - λ) xᵀ M x, and
    # the location is gᵀx, both read off the pass by polarisation on unit returns.
    function estimated_form(lam, K)
        ce = RegimeAdjustedExpWeightedVariance(; decay = lam, regime_method = nothing,
                                               min_obs = 1)
        state(x) = PO.regime_adjusted_variance_pass!(Returns(nothing), ce, reshape(x, :, 1),
                                                     1, nothing, nothing)
        E = Matrix(1.0I, K + 1, K + 1)
        R(x) = state(x).variance[1] / (1 - lam)
        r = [R(E[:, i]) for i in 1:(K + 1)]
        M = [i == j ? r[i] : (R(E[:, i] + E[:, j]) - r[i] - r[j]) / 2
             for i in 1:(K + 1), j in 1:(K + 1)]
        g = [state(E[:, i]).location[1] for i in 1:(K + 1)]
        return M, g
    end
    # Each factor from the eigenvalues on a grid of step 1/200, with the tilted variance
    # V = 1 + gᵀ(I + sM)⁻¹g of the next deviation: the root mean square and the first moment
    # read it, and the log reads the law of the estimate alone.
    function dense_factors(lam, K)
        M, g = estimated_form(lam, K)
        F = eigen(Symmetric(M))
        # The form has no component on a constant, so one eigenvalue is zero up to rounding.
        mu = max.(F.values, 0)
        gq = F.vectors' * g
        s = exp.(range(-75, 60; step = 1 / 200))
        G = [exp(-sum(log1p.(x .* mu)) / 2) for x in s]
        V = [1 + sum(gq .^ 2 ./ (1 .+ x .* mu)) for x in s]
        c = (1 - lam) / (1 - lam^K)
        f = PO.centring_factor(EstimatedCentring(), lam, K + 1)
        return (PO.regime_bias_factor(PO.RootMeanSquaredAdjusted(), s, G .* V ./ f, c,
                                      1 / 200),
                PO.regime_bias_factor(PO.FirstMomentRegimeAdjusted(), s, G .* sqrt.(V ./ f),
                                      c, 1 / 200),
                PO.regime_bias_factor(PO.LogRegimeAdjusted(), s, G, c, 1 / 200),
                PO.regime_log_variance(s, G, 1 / 200),
                PO.regime_bias_factor(PO.RootMeanSquaredAdjusted(), s, G, c, 1 / 200),
                PO.regime_bias_factor(PO.FirstMomentRegimeAdjusted(), s, G, c, 1 / 200))
    end
    lam = 2.0^(-1 / 10)
    methods = (PO.RootMeanSquaredAdjusted(), PO.FirstMomentRegimeAdjusted(),
               PO.LogRegimeAdjusted())
    tables = [PO.regime_bias_table(m, lam, 64, EstimatedCentring()) for m in methods]
    logm = PO.regime_bias_table(PO.RegimeTermMoments(PO.LogRegimeAdjusted()), lam, 64,
                                EstimatedCentring())
    # The law of the estimate alone: the deviation taken as independent of it.
    laws = [PO.regime_bias_table(m, lam, 64, EstimatedCentring(), LawDebias())
            for m in methods[1:2]]
    for K in (5, 20, 40)
        # Measured: 7e-13.
        d = dense_factors(lam, K)
        for i in 1:3
            @test isapprox(tables[i][K], d[i]; rtol = 1e-11)
        end
        @test isapprox(logm[K][3], d[4]; rtol = 1e-11)
        @test logm[K][1] == tables[1][K]
        @test isapprox(laws[1][K], d[5]; rtol = 1e-11)
        @test isapprox(laws[2][K], d[6]; rtol = 1e-11)
    end
    # Past λ^K = √ε the table holds its ratio to the pre-centred one: at a count of 400 that is
    # within 1e-9 of the recursion run to that count.
    lat = PO.estimated_bias_lattice(lam)
    for k in 1:400
        PO.estimated_bias_count!(lat, lam, k)
        k == 400 &&
            @test isapprox(PO.regime_bias_table(PO.RootMeanSquaredAdjusted(), lam, 400,
                                                EstimatedCentring())[400],
                           PO.estimated_bias_factor(PO.RootMeanSquaredAdjusted(),
                                                    PO.estimated_bias_integrals!(lat, lam,
                                                                                 k),
                                                    (1 - lam) / (1 - lam^k)); rtol = 1e-9)
        k < 400 && PO.estimated_bias_integrals!(lat, lam, k)
    end
    # The number type of the decay carries through, and a pre-centred or zero-start estimate
    # reads the table without a centring.
    @test eltype(PO.regime_bias_table(PO.FirstMomentRegimeAdjusted(), Float32(lam), 64,
                                      EstimatedCentring())) === Float32
    @test PO.regime_bias_table(PO.LogRegimeAdjusted(), lam, 64, PreCentred()) ==
          PO.regime_bias_table(PO.LogRegimeAdjusted(), lam, 64)
    @test PO.regime_bias_table(PO.LogRegimeAdjusted(), lam, 64, ZeroStartCentring()) ==
          PO.regime_bias_table(PO.LogRegimeAdjusted(), lam, 64)
    # The state of an estimator under the estimated location holds the exact table.
    @test PO.regime_bias!(Float64[], PO.RootMeanSquaredAdjusted(), lam, 30,
                          EstimatedCentring()) ==
          PO.regime_bias_table(PO.RootMeanSquaredAdjusted(), lam, 64, EstimatedCentring())[30]
    ce = RegimeAdjustedExpWeightedVariance(; decay = lam, min_obs = 1)
    st = PO.regime_adjusted_variance_pass!(Returns(nothing), ce,
                                           randn(StableRNG(1548), 40, 2), 1, nothing,
                                           nothing)
    @test st.bias ==
          PO.regime_bias_table(ce.regime_method, lam, length(st.bias), EstimatedCentring())

    # The Mahalanobis columns against the eigenvalues of the form: g = ln det(I + σM), its
    # derivative, and σ gᵀ(I + σM)⁻¹g.
    K = 60
    M, g = estimated_form(lam, K)
    F = eigen(Symmetric(M))
    mu = max.(F.values, 0)
    gq = F.vectors' * g
    x0 = log(eps()) + log1p(-lam)
    lat = PO.estimated_bias_lattice(lam, x0, 51.0, ComplexF64)
    j0 = ceil(Int, (x0 - (-61 + log1p(-lam))) / lat.h)
    xf = range(x0 - j0 * lat.h, 50 + 8 * lat.h; step = lat.h)
    cols = (; g = zeros(length(xf)), r = zeros(length(xf)), vt = zeros(length(xf)),
            rt = zeros(length(xf)))
    for k in 1:K
        PO.estimated_bias_count!(lat, lam, k)
        PO.estimated_bias_freeze!(lat)
    end
    PO.estimated_mahalanobis_columns!(cols, lat, xf, j0, lam, K)
    for j in (j0 - 50, j0 + 5, j0 + 300, j0 + 560)
        sig = exp(xf[j])
        @test isapprox(cols.g[j], sum(log1p.(sig .* mu)); rtol = 1e-11, atol = 1e-14)
        @test isapprox(cols.r[j], sum(mu ./ (1 .+ sig .* mu)); rtol = 1e-11)
        @test isapprox(cols.vt[j], sig * sum(gq .^ 2 ./ (1 .+ sig .* mu)); rtol = 1e-11)
    end
    # The three factors are within 0.05 % of a Monte Carlo of the statistic.
    f = [PO.mahalanobis_level_bias(m, lam, [200], 5, EstimatedCentring())[1]
         for m in methods]
    @test isapprox(f, [1.23597, 1.21405, 1.19265]; rtol = 1e-5)
    # Past λ^K = √ε the factor holds its ratio to the pre-centred one.
    Kh = ceil(Int, log(sqrt(eps())) / log(lam))
    f2 = PO.mahalanobis_level_bias(methods[2], lam, [Kh, Kh + 40], 2, EstimatedCentring())
    p2 = PO.mahalanobis_level_bias(methods[2], lam, [Kh, Kh + 40], 2)
    @test f2[2] / p2[2] ≈ f2[1] / p2[1]
    # A pre-centred estimate has no dependence to read, so the rule changes nothing there.
    @test PO.mahalanobis_level_bias(methods[2], lam, [40, 200], 5, PreCentred(),
                                    LawDebias()) ==
          PO.mahalanobis_level_bias(methods[2], lam, [40, 200], 5)
    @test PO.debiases(LawDebias()) &&
          PO.reads_dependence(ExactDebias()) &&
          !PO.reads_dependence(LawDebias()) &&
          !PO.reads_dependence(nothing)
    # `nothing` is the raw statistic, and the raw variance state on the separate path (#1867).
    @test !PO.debiases(nothing)
    # Every rule debiases, because `nothing` spells the raw statistic, so the method on the
    # family serves a rule that a caller writes (#1875).
    @test PO.debiases(ExactDebias()) && PO.debiases(ProbeRegimeDebias())
    @test PO.correlation_variance(nothing, [0.5, 2.0], lam, [1, 3]) == [0.5, 2.0]
    @test RegimeAdjustedExpWeightedCovariance(; debias = nothing, cor_vol = nothing).debias ===
          nothing
    # The state of an estimator holds the table of its rule.
    ce = RegimeAdjustedExpWeightedVariance(; decay = lam, min_obs = 1, debias = LawDebias())
    st = PO.regime_adjusted_variance_pass!(Returns(nothing), ce,
                                           randn(StableRNG(1549), 40, 2), 1, nothing,
                                           nothing)
    @test st.bias ==
          PO.regime_bias_table(ce.regime_method, lam, length(st.bias), EstimatedCentring(),
                               LawDebias())
    # #1724: at a small block and a small count the root-mean-squared factor was NaN, because a
    # central difference in `t` stepped far past the range where its columns are linear. The
    # complex step has no such range.
    f = PO.mahalanobis_level_bias(methods[1], lam, [6, 7, 30], 2, EstimatedCentring())
    @test isapprox(f, [2.01020, 1.76105, 1.14720]; rtol = 1e-5)
    # Every node of the interpolation is finite, up to eight assets.
    for (hl, n) in [(10, 2), (10, 3), (10, 8), (40, 2)]
        nd = PO.mahalanobis_bias_nodes(methods[1], 2.0^(-1 / hl), n, EstimatedCentring(),
                                       ExactDebias())
        @test all(isfinite, nd.ratio)
    end

    # The grid of #1724 (#1773). The round-off of the cause grows as the count of assets and
    # the half-life fall, so at a half-life of 5 every count of 2 to 12 assets, every method
    # and every debias rule is checked. At half-lives of 10 and 40 the six pairs of a method and
    # a rule rotate over the counts.
    rules = [(m, d) for m in methods for d in (ExactDebias(), LawDebias())]
    for n in 2:12, (m, d) in rules
        nd = PO.mahalanobis_bias_nodes(m, 2.0^(-1 / 5), n, EstimatedCentring(), d)
        @test all(isfinite, nd.ratio)
    end
    for hl in (10, 40), n in 2:12
        m, d = rules[mod1(n + (hl == 40 ? 1 : 0), 6)]
        nd = PO.mahalanobis_bias_nodes(m, 2.0^(-1 / hl), n, EstimatedCentring(), d)
        @test all(isfinite, nd.ratio)
    end
end
