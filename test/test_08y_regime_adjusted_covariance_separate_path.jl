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
                                               regime_mult_bounds = (0.7, 1.6),
                                               centring = PreCentred(), min_val = 1e-12,
                                               debias = nothing, kwargs...)
end

#=
Issue #1431. The squared Mahalanobis distance of a correctly calibrated return is `χ²_n R`, with
`R = 1 / S` and `S` the Schur complement of one direction in the weighted Wishart `W`. Each regime
method reads its own moment of `R`: `E[R]` for the root mean square, `E[√R]²` for the first moment
and `exp(E[ln R])` for the log. The fixed point `b` of #1415 is a deterministic equivalent of the
first moment alone, 0.55 % high at 12 assets and a half-life of 10, and dividing every method by
it gave squared multipliers of 0.994, 0.975 and 0.956. `mahalanobis_level_bias` computes each
moment by a recursion over the `n - 1` other directions, which is exact at one asset and at equal
weights, and `mahalanobis_regime_bias!` interpolates it over the count of observations
(ADR 0190).
=#
@testset "the Mahalanobis statistic divides by the bias its method reads" begin
    methods = (PO.RootMeanSquaredAdjusted(), PO.FirstMomentRegimeAdjusted(),
               PO.LogRegimeAdjusted())
    # At equal weights `R = K / χ²(K - n + 1)`, the law of `inverse_wishart_bias` at `ν = K`. A
    # half-life of 1e6 makes the 30 weights equal to within 2e-5. Measured at 12 assets: 2.4e-8,
    # 1.7e-8 and 1.1e-8.
    for n in (2, 12), m in methods
        @test isapprox(PO.mahalanobis_level_bias(m, 2.0^(-1 / 1e6), [30], n)[1],
                       PO.inverse_wishart_bias(m, 30 / (30 - n - 1), n); rtol = 1e-6)
    end
    # At one asset the recursion takes no step, and the factor is the exact table of the scalar
    # estimator.
    lam = 2.0^(-1 / 10)
    for m in methods
        @test isapprox(PO.mahalanobis_level_bias(m, lam, [200], 1)[1],
                       PO.regime_bias_table(m, lam, 200)[200]; rtol = 1e-9)
    end
    # A Monte Carlo of one million draws at 12 assets, a half-life of 10 and 400 observations gave
    # 1.6138, 1.5827 and 1.5524, each with a relative standard error of 3e-4. The recursion gives
    # 1.6132, 1.5821 and 1.5519, below the truth by the sign its one approximation predicts. The
    # moments are ordered by Jensen's inequality, and the fixed point is 0.55 % above the mean.
    f = [PO.mahalanobis_level_bias(m, lam, [400], 12)[1] for m in methods]
    for (fi, mc) in zip(f, (1.6138, 1.5827, 1.5524))
        @test isapprox(fi, mc; rtol = 1.5e-3)
    end
    @test f[1] > f[2] > f[3]
    @test PO.mahalanobis_bias(lam, 400, 12) > 1.004 * f[1]

    # The interpolation over the count of observations reproduces the recursion between its
    # nodes, and it reads the node exactly at the gate. A count past saturation reads the last node.
    for (m, K) in zip(methods, (23, 61, 150))
        store = PO.regime_bias_store(PO.MahalanobisTarget(), lam, Float64).nodes
        @test isapprox(PO.mahalanobis_regime_bias!(store, m, lam, K, 12),
                       PO.mahalanobis_level_bias(m, lam, [K], 12)[1]; rtol = 1e-7)
        @test collect(keys(store)) == [12]
        @test PO.mahalanobis_regime_bias!(store, m, lam, 16, 12) ≈
              PO.mahalanobis_level_bias(m, lam, [16], 12)[1]
        Ksat = PO.mahalanobis_bias_saturation(lam, 12)
        @test PO.mahalanobis_regime_bias!(store, m, lam, 10 * Ksat, 12) ==
              PO.mahalanobis_regime_bias!(store, m, lam, Ksat, 12)
    end

    # On iid Normal returns the squared multiplier is the mean of the transformed statistic,
    # which is one when the statistic is correct. Eight seeds gave 1.0000 ± 0.0020, 0.9999 ±
    # 0.0011 and 0.9997 ± 0.0010, where the fixed point gave 0.994, 0.975 and 0.956.
    rng = StableRNG(1431)
    na, nr = 12, 12000
    A = randn(rng, na, na)
    U = cholesky(Symmetric(A * transpose(A) / na + Diagonal(rand(rng, na)))).U
    R = randn(rng, nr, na) * U .* 0.01
    base = (; decay = lam, min_obs = 5, regime_mult_bounds = nothing,
            regime_decay = 2.0^(-1 / 500), regime_min_obs = 1, centring = PreCentred())
    function multiplier(method)
        on = RegimeAdjustedExpWeightedCovariance(; base...,
                                                 regime_target = PO.MahalanobisTarget(),
                                                 regime_method = method)
        off = RegimeAdjustedExpWeightedCovariance(; base..., regime_method = nothing)
        return mean(cov(on, R) ./ cov(off, R))
    end
    for m in methods
        @test 0.98 < multiplier(m) < 1.02
    end

    # The state keeps one set of nodes for each count of assets it meets, and a copy keeps its
    # own. Without the correction the state keeps no store.
    fit(; extra...) = partial_fit!(RegimeAdjustedExpWeightedCovariance(; base..., extra...,
                                                                       regime_target = PO.MahalanobisTarget()),
                                   R[1:60, :]).cache
    st = fit()
    @test st.bias.nodes isa AbstractDict && collect(keys(st.bias.nodes)) == [na]
    # The store and its node records are structs that hold arrays, and `==` on a struct is `===`,
    # so the test compares the copy field by field.
    same_fields1431(a, b) = all(k -> isequal(getfield(a, k), getfield(b, k)),
                                fieldnames(typeof(a)))
    cb = copy(st).bias
    @test cb !== st.bias && cb.nodes !== st.bias.nodes
    @test isequal(cb.kappa, st.bias.kappa) && isequal(cb.spread, st.bias.spread)
    @test collect(keys(cb.nodes)) == collect(keys(st.bias.nodes))
    @test all(k -> same_fields1431(cb.nodes[k], st.bias.nodes[k]), keys(st.bias.nodes))
    @test isnothing(fit(; debias = nothing).bias)
end

#=
Issue #1437. On the separate correlation path the block is `D R̂ D`, with the volatilities from
the variance at `decay` and the correlation at `cor_decay`. The Mahalanobis factor at `cor_decay`
holds the noise of the diagonal at `cor_decay`, so the noisier variance at `decay` left the
statistic 3 % too large. At `R = I` and equal weights the correlation is
independent of the variances, so the diagonal enters through `E[1/Q]` alone, and
`variance_noise_bias!` multiplies the factor by the ratio of that moment at the two decays. The
maintainer ruled that the one factor serves the three methods, and that the next-order parts go to
a child issue of map #1375; #1439 then added the spread of each method (the testset below).
=#
@testset "the separate path divides by the noise of its variance" begin
    lam, lamc = 2.0^(-1 / 10), 2.0^(-1 / 20)
    RMS = PO.RootMeanSquaredAdjusted()
    sep = RegimeAdjustedExpWeightedCovariance(; decay = lam, cor_decay = lamc,
                                              regime_target = PO.MahalanobisTarget(),
                                              regime_method = RMS)
    # For the mean the factor is the ratio of the two exact tables, and one on one decay.
    store = PO.regime_bias_store(PO.MahalanobisTarget(), lamc, Float64)
    for K in (5, 40, 3000)
        tv = PO.regime_bias!(Float64[], RMS, lam, K)
        tc = PO.regime_bias!(Float64[], RMS, lamc, K)
        @test PO.variance_noise_bias!(store, sep, K, 12) ≈ tv / tc rtol = 1e-14
    end
    store = PO.regime_bias_store(PO.MahalanobisTarget(), lamc, Float64)
    one_decay = RegimeAdjustedExpWeightedCovariance(; decay = lam,
                                                    regime_target = PO.MahalanobisTarget())
    @test PO.variance_noise_bias!(store, one_decay, 40, 12) == 1 && isempty(store.kappa)
    # At 12 assets, a half-life of 10 and a correlation half-life of 20 the steady-state factor
    # is 1.0347.
    @test PO.variance_noise_bias!(store, sep, 10^5, 12) ≈ 1.0347 atol = 1e-4

    # On iid Normal returns the squared multiplier is one when the statistic is correct.
    # Measured on this seed: 1.0036, 1.0023 and 0.9994, and 1.0036, 1.0004 and 0.9957 before the
    # per-method term of #1439. Eight seeds gave 0.9975 ± 0.0013, 0.9970 ± 0.0007 and
    # 0.9964 ± 0.0012, from 0.9975, 0.9952 and 0.9927 with one factor for the three methods and
    # 1.0321, 1.0297 and 1.0272 with the factor at `cor_decay` alone; the true factor of the
    # block, measured without return noise over 64 seeds, is within 0.9 % of the corrected one at
    # correlations of 0, of a random factor model and of 0.8 (#1447).
    rng = StableRNG(1437)
    na, nr = 12, 12000
    A = randn(rng, na, na)
    U = cholesky(Symmetric(A * transpose(A) / na + Diagonal(rand(rng, na)))).U
    R = randn(rng, nr, na) * U .* 0.01
    base = (; decay = lam, cor_decay = lamc, min_obs = 5, regime_mult_bounds = nothing,
            regime_decay = 2.0^(-1 / 500), regime_min_obs = 1, centring = PreCentred())
    function multiplier(method; extra...)
        on = RegimeAdjustedExpWeightedCovariance(; base..., extra...,
                                                 regime_target = PO.MahalanobisTarget(),
                                                 regime_method = method)
        off = RegimeAdjustedExpWeightedCovariance(; base..., extra...,
                                                  regime_method = nothing)
        return mean(cov(on, R) ./ cov(off, R))
    end
    mults = map(multiplier, (RMS, PO.FirstMomentRegimeAdjusted(), PO.LogRegimeAdjusted()))
    @test all(m -> 0.98 < m < 1.02, mults)
    # The per-method term of #1439 brings Log to 0.0042 of RMS on this seed, from 0.0079.
    @test mults[1] - mults[3] < 0.006
    # The statistic reads no lags, so the multiplier is the same with them.
    @test multiplier(RMS; hac_lags = 2, min_obs = 17) ≈ multiplier(RMS; min_obs = 17)

    # The state of the separate path fills the table, and a copy keeps its own.
    st = partial_fit!(RegimeAdjustedExpWeightedCovariance(; base...,
                                                          regime_target = PO.MahalanobisTarget()),
                      R[1:60, :]).cache
    @test !isempty(st.bias.kappa) && copy(st).bias.kappa !== st.bias.kappa
end

#=
Issue #1439. The noisier variance at `decay` also spreads the statistic, which lowers the root and
the log that `FirstMomentRegimeAdjusted` and `LogRegimeAdjusted` read. At one asset the block is the
variance alone, so the exact factor is the method's own table at `decay`. The factor of the
separate path multiplies `κ` by the ratio of the method's moment to the mean's at the two decays,
to the power `3 / (n + 2)`: exact at one asset, of the second order on a sphere of `n` independent
terms, and one for the mean. The maintainer ruled on #1439 that this term lands at its strength at
`R = I`, and that the mean at a correlated `R` goes to a child issue of map #1375.
=#
@testset "the separate path divides each method by the spread of its variance" begin
    lam, lamc = 2.0^(-1 / 10), 2.0^(-1 / 20)
    RMS, FM, LG = PO.RootMeanSquaredAdjusted(), PO.FirstMomentRegimeAdjusted(),
                  PO.LogRegimeAdjusted()
    sep(m) = RegimeAdjustedExpWeightedCovariance(; decay = lam, cor_decay = lamc,
                                                 regime_method = m,
                                                 regime_target = PO.MahalanobisTarget())
    table(m, d) = PO.regime_bias_table(m, d, 3000)
    tv, tc = table(RMS, lam), table(RMS, lamc)
    for m in (RMS, FM, LG)
        mv, mc = table(m, lam), table(m, lamc)
        for K in (5, 40, 3000), n in (1, 12)
            store = PO.regime_bias_store(PO.MahalanobisTarget(), lamc, Float64)
            spread = (mv[K] / tv[K]) / (mc[K] / tc[K])
            @test PO.variance_noise_bias!(store, sep(m), K, n) ≈
                  tv[K] / tc[K] * spread^(3 / (n + 2)) rtol = 1e-14
        end
    end
    # The mean does not read the count of assets.
    store = PO.regime_bias_store(PO.MahalanobisTarget(), lamc, Float64)
    @test PO.variance_noise_bias!(store, sep(RMS), 40, 1) ==
          PO.variance_noise_bias!(store, sep(RMS), 40, 12)

    # At one asset the factor at `cor_decay` times this factor is the method's table at `decay`.
    for m in (RMS, FM, LG)
        store = PO.regime_bias_store(PO.MahalanobisTarget(), lamc, Float64)
        b = PO.mahalanobis_regime_bias!(store.nodes, m, lamc, 40, 1)
        @test b * PO.variance_noise_bias!(store, sep(m), 40, 1) ≈
              PO.regime_bias_table(m, lam, 40)[40] rtol = 1e-9
    end

    # At 12 assets, a half-life of 10 and a correlation half-life of 20 the power of the ratio is
    # 0.9981 and 0.9963 in the steady state. Against the true
    # factor of the block, measured without return noise over 64 seeds at `R = I`, the three
    # methods then read 1.0018, 1.0018 and 1.0017, from 1.0018, 0.9999 and 0.9980.
    # The table of the ratio belongs to the method of the state, so each method takes a store.
    steady(m) = PO.variance_noise_bias!(PO.regime_bias_store(PO.MahalanobisTarget(), lamc,
                                                             Float64), sep(m), 10^5, 12)
    @test steady(FM) / steady(RMS) ≈ 0.9981 atol = 1e-4
    @test steady(LG) / steady(RMS) ≈ 0.9963 atol = 1e-4

    # A `Float32` state keeps its type.
    ce32 = RegimeAdjustedExpWeightedCovariance(; decay = 2.0f0^(-1.0f0 / 10),
                                               cor_decay = 2.0f0^(-1.0f0 / 20),
                                               regime_target = PO.MahalanobisTarget())
    store32 = PO.regime_bias_store(PO.MahalanobisTarget(), ce32.cor_decay, Float32)
    @test PO.variance_noise_bias!(store32, ce32, 40, 12) isa Float32
end

#=
Issue #1729. The variance state of the separate path is seeded at zero, so after `K` steps it
holds `1 - λ^K` times the variance. A product divided by the raw state carries the weight
`1 / (1 - λ^K)`, so the first products of the correlation weigh more than the bias tables assume.
`BiasCorrectedVolatility()`, the default, divides the state by its weight first. On a replica with
200 000 draws, at 4 uncorrelated assets and 20 observations, the factor of `PortfolioTarget` read
3.5 % high under the raw rule and 0.05 % low under the default (ADR 0218).
=#
@testset "the separate path standardises by the bias-corrected variance" begin
    @test RegimeAdjustedExpWeightedCovariance().cor_vol === BiasCorrectedVolatility()
    lam, lamc = 2.0^(-1 / 10), 2.0^(-1 / 20)
    function replica(X, corrected)
        T, n = size(X)
        v = zeros(n)
        Q = zeros(n, n)
        for t in 1:T
            x = X[t, :]
            v .= lam .* v .+ (1 - lam) .* x .^ 2
            s = x ./ sqrt.(corrected ? v ./ (1 - lam^t) : v)
            Q .= lamc .* Q .+ (1 - lamc) .* s .* transpose(s)
        end
        vh = v ./ (1 - lam^T)
        return Q ./ sqrt.(LinearAlgebra.diag(Q) * transpose(LinearAlgebra.diag(Q))) .*
               sqrt.(vh * transpose(vh))
    end
    sep(rule) = RegimeAdjustedExpWeightedCovariance(; decay = lam, cor_decay = lamc,
                                                    min_obs = 1, regime_method = nothing,
                                                    centring = PreCentred(), cor_vol = rule)
    X = randn(StableRNG(1729), 30, 5) .* transpose(1:5)
    # Measured: 1.1e-15 under the raw rule and 1.3e-15 under the default. The two rules differ by
    # up to 5.1 relative on one cell at 30 rows, and not at all at 1200.
    @test isapprox(cov(sep(BiasCorrectedVolatility()), X), replica(X, true); rtol = 1e-12)
    @test isapprox(cov(sep(nothing), X), replica(X, false); rtol = 1e-12)
    # The two rules differ in the warm-up only.
    @test !isapprox(cov(sep(BiasCorrectedVolatility()), X), cov(sep(nothing), X);
                    rtol = 1e-4)
    Y = randn(StableRNG(1729), 1200, 5) .* transpose(1:5)
    @test isapprox(cov(sep(BiasCorrectedVolatility()), Y), cov(sep(nothing), Y);
                   rtol = 1e-10)
    # The rule acts on the separate path alone.
    one_decay(rule) = RegimeAdjustedExpWeightedCovariance(; decay = lam, min_obs = 1,
                                                          regime_method = nothing,
                                                          cor_vol = rule)
    @test cov(one_decay(BiasCorrectedVolatility()), X) == cov(one_decay(nothing), X)
    # Under `EstimatedCentring()`, the default, the first row of an asset gives no term, so the
    # weight of the variance state counts one step less (#1773). The replica takes each
    # deviation from the normalised location of the rows before it, divided by the root of its
    # factor `1 + S₂ / S₁²`. Measured: 1.6e-15 under the default rule and 2.1e-15 under the raw
    # rule. A weight that counts the first row as a term misses by 0.20 under the default rule.
    function centred_replica(X, corrected)
        T, n = size(X)
        v = zeros(n)
        Q = zeros(n, n)
        num = zeros(n)
        s1 = s2 = 0.0
        for t in 1:T
            x = X[t, :]
            if t > 1
                u = (x .- num ./ s1) ./ sqrt(1 + s2 / s1^2)
                v .= lam .* v .+ (1 - lam) .* u .^ 2
                s = u ./ sqrt.(corrected ? v ./ (1 - lam^(t - 1)) : v)
                Q .= lamc .* Q .+ (1 - lamc) .* s .* transpose(s)
            end
            num .= lam .* num .+ (1 - lam) .* x
            s1 = lam * s1 + (1 - lam)
            s2 = lam^2 * s2 + (1 - lam)^2
        end
        vh = v ./ (1 - lam^(T - 1))
        return Q ./ sqrt.(LinearAlgebra.diag(Q) * transpose(LinearAlgebra.diag(Q))) .*
               sqrt.(vh * transpose(vh))
    end
    csep(rule) = RegimeAdjustedExpWeightedCovariance(; decay = lam, cor_decay = lamc,
                                                     min_obs = 1, regime_method = nothing,
                                                     cor_vol = rule)
    @test csep(nothing).centring === EstimatedCentring()
    Xm = X .+ transpose(0.5:0.5:2.5)
    @test isapprox(cov(csep(BiasCorrectedVolatility()), Xm), centred_replica(Xm, true);
                   rtol = 1e-12)
    @test isapprox(cov(csep(nothing), Xm), centred_replica(Xm, false); rtol = 1e-12)
    # The state scales the product of the two volatilities of a pair by its correlation, so
    # the entries `(i, j)` and `(j, i)` are one number (#2523).
    @test issymmetric(foldl(partial_fit!, eachrow(Xm);
                            init = csep(BiasCorrectedVolatility())).cache.covariance)
end

#=
Issue #1730. The separate path writes the row of an asset into its covariance block only while the
diagonal of the correlation state is above `min_val`. An asset whose returns become constant loses
that diagonal at `cor_decay`, while its variance decays at `decay`. The regime statistic read the
zero row of such an asset, and `PortfolioTarget` and `DiagonalTarget` floored its variance at
`min_val`, so one row scored about 1e12. A block of uneven histories can also be indefinite, and a
direction's variance at or below zero was floored the same way. The statistic now scores only a
built asset, and `PortfolioTarget` refuses a direction with a variance at or below `min_val`
(ADR 0218).
=#
@testset "the separate path scores no unbuilt block" begin
    X = 0.01 .* randn(StableRNG(1730), 70, 3)
    X[21:69, 3] .= 0
    function sep(target)
        return RegimeAdjustedExpWeightedCovariance(; decay = 0.99, cor_decay = 0.5,
                                                   min_obs = 5,
                                                   regime_mult_bounds = nothing,
                                                   regime_min_obs = 1,
                                                   centring = PreCentred(),
                                                   regime_target = target)
    end
    # At row 69 the asset has a variance and no diagonal of the correlation state, so its row is
    # zero and it is not built. Row 70 scores the other two assets alone, so a mask that removes
    # the asset at that row gives the same state.
    mask = trues(70, 3)
    mask[70, 3] = false
    for target in (PortfolioTarget(; w = fill(1 / 3, 3)), PO.DiagonalTarget())
        ce = sep(target)
        cache = partial_fit!(ce, X[1:69, :]).cache
        @test cache.variance[3] > 1e-6 && cache.cor_state[3, 3] < 1e-12
        @test PO.regime_block_built(cache, ce) == [true, true, false]
        @test iszero(cache.covariance[3, :]) && iszero(cache.covariance[:, 3])
        full = partial_fit!(ce, X).cache
        masked = partial_fit!(ce, X; emsk = mask).cache
        @test isequal(full.regime_state, masked.regime_state)
        @test 0 < full.regime_state < 10
    end

    # A direction with a variance below zero is refused rather than scored at 1e12.
    C = [1.0 -0.9 -0.9; -0.9 1.0 -0.9; -0.9 -0.9 1.0]
    eqw = PortfolioTarget(; w = fill(1 / 3, 3))
    @test sum(C) < 0
    @test isnothing(PO.regime_statistic(eqw, X[1, :], C, collect(1:3), 1e-12))

    # A constant asset has a variance of zero and a zero row, and it stays built.
    Xc = 0.01 .* randn(StableRNG(1730), 40, 3)
    Xc[:, 3] .= 0
    ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay = 0.95, min_obs = 2,
                                             centring = PreCentred())
    @test all(PO.regime_block_built(partial_fit!(ce, Xc).cache, ce))
    # The path with one decay steps every entry at each row, so every asset is built.
    one_decay = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 2)
    @test PO.regime_block_built(partial_fit!(one_decay, Xc).cache, one_decay) === true
end

#=
Issue #631. The separate path wrote its covariance block only when every active asset had a
diagonal of the correlation state above `min_val`, so one asset without it kept the block of every
other asset at the row before. Now the row of such an asset is zero, and the other assets take
their row, with and without lags.
=#
@testset "a late listing holds no row of the other assets" begin
    X = randn(StableRNG(631), 60, 3) .* [0.01 0.02 0.015]
    X[1:20, 3] .= NaN
    for hac_lags in (nothing, 2)
        ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay = 0.95, hac_lags,
                                                 min_obs = 3, regime_min_obs = 1)
        both, report, built = Matrix{Float64}[], Matrix{Float64}[], Bool[]
        PO.regime_adjusted_covariance_pass!(ce, X, 1, nothing, nothing) do i, c
            push!(both, c.covariance[1:2, 1:2])
            push!(report, PO.bias_corrected_covariance(c, ce)[1:2, 1:2])
            push!(built, all(PO.regime_block_built(c, ce)))
            return nothing
        end
        alone, single = Matrix{Float64}[], Matrix{Float64}[]
        PO.regime_adjusted_covariance_pass!(ce, X[:, 1:2], 1, nothing, nothing) do i, c
            push!(alone, copy(c.covariance))
            push!(single, PO.bias_corrected_covariance(c, ce))
            return nothing
        end
        @test all(i -> isapprox(both[i], alone[i]; rtol = 1e-12), eachindex(alone))
        @test all(i -> isapprox(report[i], single[i]; rtol = 1e-12, nans = true),
                  eachindex(single))
        # The new asset lists at row 21. Its first deviation is at row 22, where it is built.
        @test built[22]
    end
end

#=
An asset with no variance has no scale. The regime statistic scored a constant asset: the
diagonal target floored its variance and counted it, and the portfolio target gave it an
inverse-volatility weight of about 1e6, so the direction had a variance near zero and each row was
refused. Now the statistic leaves the asset out, so the regime state is the state of the other
assets alone. On the separate path, the report normalised a correlation state whose diagonal was
at or below `min_val` by a floor of `min_val`, which turned a small off-diagonal mean into a
correlation of one. Now that asset has a zero correlation.
=#
@testset "an asset with no variance moves no regime statistic and reports no correlation" begin
    Xc = 0.01 .* randn(StableRNG(2401), 60, 4)
    Xc[:, 4] .= 0
    for target in (PO.PortfolioTarget(), PO.DiagonalTarget()), cor_decay in (nothing, 0.95)
        ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay = cor_decay,
                                                 min_obs = 3, regime_min_obs = 1,
                                                 regime_target = target,
                                                 centring = PreCentred())
        with = partial_fit!(ce, Xc).cache
        alone = partial_fit!(ce, Xc[:, 1:3]).cache
        @test with.n_regime_obs == alone.n_regime_obs > 0
        @test isapprox(with.regime_state, alone.regime_state; rtol = 1e-12)
    end

    X = 0.01 .* randn(StableRNG(2402), 40, 3)
    ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay = 0.95, min_obs = 2,
                                             centring = PreCentred())
    cache = partial_fit!(ce, X).cache
    # A diagonal mean at the floor beside an off-diagonal mean that is not near zero.
    cache.cor_state[3, 3] = 1e-14
    cache.cor_state[1, 3] = cache.cor_state[3, 1] = 0.3 * cache.cor_weight[1, 3]
    rho = PO.pair_weighted_correlation(PO.reported_pairs(nothing, ce.pair_variance,
                                                         cache.cor_state, cache.cor_weight,
                                                         cache.shared, 1:3)..., ce.min_val)
    @test iszero(rho[3, 1:2]) && iszero(rho[1:2, 3])
    @test rho[3, 3] == 1
    # A variance at or below `min_val` keeps its diagonal and loses its off-diagonals.
    cache = partial_fit!(ce, X).cache
    cache.variance[2] = 1e-14
    S = PO.bias_corrected_covariance(cache, ce)
    @test iszero(S[2, [1, 3]]) && iszero(S[[1, 3], 2])
    K = PO.centring_terms(ce.centring, cache.obs_count[2])
    @test S[2, 2] ≈ 1e-14 / (1 - ce.decay^K)
    @test S[1, 3] != 0
end

#=
Issue #1736. A block of assets with different histories can be indefinite, and a direction with a
small positive variance on it scores a large statistic. On seed 398 of the case below, at a
correlation of 0.9 and with holidays in a third of the cells, the block after 9 rows has the
smallest eigenvalue -0.43, and the next row scores 19 for each asset. `PortfolioTarget`
holds the rule in its field `indefinite`: `RefuseIndefiniteWarmup()`, the default, refuses such a
block while the gate of the Mahalanobis target for the same assets is closed;
`ClipIndefiniteBlock()` clips the eigenvalues of its correlation; `ScoreIndefiniteBlock()` scores
it as it is.
=#
@testset "PortfolioTarget names the rule for an indefinite block" begin
    na, rho = 8, 0.9
    U = cholesky(Symmetric(fill(rho, na, na) + (1 - rho) * I)).U
    sig = collect(range(0.5, 2.0; length = na))
    rng = StableRNG(398)
    X = (randn(rng, 14, na) * U) .* transpose(sig)
    X[rand(rng, 14, na) .< 0.35] .= NaN
    X = X[1:9, :]
    row = (randn(StableRNG(398), 14, na) * U)[10, :] .* sig
    # The blocks of this set are indefinite because each variance reads its own rows. A fit of
    # each pair on its shared rows gives a block that is closer to a correlation matrix.
    function sep(rule; target = PortfolioTarget(; indefinite = rule),
                 pair_variance = OwnRowVariance(), kw...)
        return RegimeAdjustedExpWeightedCovariance(; kw..., pair_variance = pair_variance,
                                                   decay = 2.0^(-1 / 10),
                                                   cor_decay = 2.0^(-1 / 20), min_obs = 5,
                                                   regime_mult_bounds = nothing,
                                                   regime_decay = 2.0^(-1 / 6000),
                                                   regime_min_obs = 1,
                                                   centring = PreCentred(),
                                                   regime_target = target,
                                                   regime_method = PO.RootMeanSquaredAdjusted())
    end
    @test PortfolioTarget().indefinite === RefuseIndefiniteWarmup()
    # A fit of 9 rows, then the transformed statistic of row 10 over the assets that it scores.
    idx = [2, 3, 4, 6, 7, 8]
    function state(rule)
        ce = sep(rule)
        cache = partial_fit!(ce, X).cache
        @test all(>=(5), cache.obs_count[idx])
        C = PO.regime_covariance_block(cache, ce, idx)
        stats = PO.regime_target_statistic(ce.regime_target, cache, ce, row, idx)
        return eigmin(Symmetric(C)),
               isnothing(stats) ? nothing : only(first(stats)) / last(stats)
    end
    lo, score = state(ScoreIndefiniteBlock())
    @test lo < -0.4 && score > 19
    let ce = sep(ScoreIndefiniteBlock(); pair_variance = SharedRowVariance())
        C = PO.regime_covariance_block(partial_fit!(ce, X).cache, ce, idx)
        @test lo < eigmin(Symmetric(C)) < 0
    end
    # The block is young and indefinite, so the default rule does not score the row.
    @test isnothing(state(RefuseIndefiniteWarmup())[2])
    # The Mahalanobis target holds the same rule, and it refuses the same young block. The
    # rule acts on the block: the refusal drops it, and the score keeps it. A kept block this
    # indefinite then fails the Cholesky of the target, so the statistic does not show the
    # rule.
    for (rule, refused) in
        ((RefuseIndefiniteWarmup(), true), (ScoreIndefiniteBlock(), false))
        ce = sep(rule; target = MahalanobisTarget(; indefinite = rule))
        cache = partial_fit!(ce, X).cache
        C = PO.regime_covariance_block(cache, ce, idx)
        @test isnothing(PO.indefinite_block(ce.regime_target.indefinite, C, true)) ==
              refused
    end
    # With no debias the bias factor is one, so the statistic of the young block reaches the
    # rule, and the refusal returns `nothing`.
    let rule = RefuseIndefiniteWarmup()
        ce = sep(rule; target = MahalanobisTarget(; indefinite = rule), debias = nothing)
        cache = partial_fit!(ce, X).cache
        @test isnothing(PO.regime_target_statistic(ce.regime_target, cache, ce, row, idx))
    end
    # The clip keeps the row, and it scores it on the block with no negative eigenvalue
    # (measured 20.4).
    @test 0 < state(ClipIndefiniteBlock())[2] != score

    # The rules on one block: the warm-up rule refuses only a young block with a negative
    # eigenvalue. A singular block of two rows over three assets is positive semidefinite, and it
    # is kept.
    C = [1.0 0.9 0.9; 0.9 1.0 -0.9; 0.9 -0.9 1.0] .* (2 .* transpose([1.0, 2.0, 3.0]))
    C = (C + transpose(C)) / 2
    P = [2.0 0.5 0.1; 0.5 3.0 0.2; 0.1 0.2 4.0]
    @test eigmin(Symmetric(C)) < 0
    @test isnothing(PO.indefinite_block(RefuseIndefiniteWarmup(), C, true))
    @test PO.indefinite_block(RefuseIndefiniteWarmup(), C, false) === C
    @test PO.indefinite_block(RefuseIndefiniteWarmup(), P, true) === P
    Z = [1.0 2.0 0.5; -0.5 1.0 2.0]
    S = transpose(Z) * Z
    @test !isposdef(S) && PO.indefinite_block(RefuseIndefiniteWarmup(), S, true) === S
    @test PO.indefinite_block(ScoreIndefiniteBlock(), C, true) === C
    Cc = PO.indefinite_block(ClipIndefiniteBlock(), C, true)
    @test Cc !== C && diag(Cc) ≈ diag(C) && eigmin(Symmetric(Cc)) > -1e-12
    @test PO.indefinite_block(ClipIndefiniteBlock(), P, false) == P

    # The block is young until the gate of the Mahalanobis target opens, at `n + 4` terms.
    @test !PO.regime_bias_open(ExactDebias(), na, na + 3)
    @test PO.regime_bias_open(ExactDebias(), na, na + 4)

    # A holiday block stays indefinite after the gate opens, and the default rule still scores
    # it as it is. Half of the cells are holidays, at a correlation of 0.9, and row 53 meets an
    # old indefinite block over six assets, 22 terms at least (R16 of #1630).
    Uh = cholesky(Symmetric(fill(0.9, na, na) + 0.1 * I)).U
    rng = StableRNG(15)
    Xh = (randn(rng, 150, na) * Uh) .* transpose(sig)
    Xh[rand(rng, 150, na) .< 0.5] .= NaN
    function row_stat(rule, t)
        ce = sep(rule)
        cache = partial_fit!(ce, Xh[1:(t - 1), :]).cache
        idx = findall(!isnan, Xh[t, :])
        C = PO.regime_covariance_block(cache, ce, idx)
        K = PO.centring_terms(ce.centring, minimum(view(cache.obs_count, idx)))
        gate = PO.regime_bias_open(ExactDebias(), length(idx), K)
        stat = PO.regime_target_statistic(ce.regime_target, cache, ce, Xh[t, :], idx)
        return eigmin(Symmetric(Matrix(C))), gate, stat
    end
    lo, gate, stat = row_stat(RefuseIndefiniteWarmup(), 53)
    @test findall(!isnan, Xh[53, :]) == [1, 3, 5, 6, 7, 8]
    @test lo < -1 && gate && !isnothing(stat)
    @test isequal(stat, row_stat(ScoreIndefiniteBlock(), 53)[3])
    @test !isequal(stat, row_stat(ClipIndefiniteBlock(), 53)[3])
end

#=
Issue #1727. The level recursion of `mahalanobis_level_bias` takes the mean log-determinant of each
level inside the exponential, so near the gate it reads 0.2 % to 1.3 % low against a Monte Carlo
of the statistic. `MahalanobisTarget(; recursion = GaussianLevelRecursion())` carries the
covariance of the log-determinant too, a second-order closure, and reads within the noise. The
default stays `MeanLevelRecursion()`. Issue #1738 compares the two on the forecasts of the
estimator.
=#
@testset "the Mahalanobis target names the rule of its level recursion" begin
    methods = (PO.RootMeanSquaredAdjusted(), PO.FirstMomentRegimeAdjusted(),
               PO.LogRegimeAdjusted())
    @test MahalanobisTarget().recursion === MeanLevelRecursion()
    @test MahalanobisTarget(; recursion = GaussianLevelRecursion()).recursion ===
          GaussianLevelRecursion()
    @test isnothing(PO.mahalanobis_recursion_ratio(MeanLevelRecursion(), methods[1], 0.9,
                                                   [10, 20], 5, 9, 400))
    # The default rule reads the factor of the recursion, as before #1727.
    lam = 2.0^(-1 / 10)
    store = PO.regime_bias_store(MahalanobisTarget(), lam, Float64).nodes
    @test PO.mahalanobis_regime_bias!(store, methods[2], lam, 30, 5) ==
          PO.mahalanobis_regime_bias!(Dict{Int, Any}(), methods[2], lam, 30, 5,
                                      PreCentred(), ExactDebias(), MeanLevelRecursion())

    # A Monte Carlo of 2 million draws of the law of the statistic (Rao-Blackwellised over the n
    # directions), per (half-life, n, K): the factors of the three methods and their relative
    # standard errors. The mean recursion reads them 0.2 % to 0.7 % low; the closure reads within 3
    # standard errors (measured +0.10 %, +0.08 % and +0.07 %).
    ref, se = [4.069916, 3.45753, 2.990133], [4.9e-4, 3.5e-4, 2.9e-4]
    d, n, K = 2.0^(-1 / 2), 5, 10
    f = PO.level_closure_factors(methods, d, K, n)
    level = [PO.mahalanobis_level_bias(m, d, [K], n)[1] for m in methods]
    for i in 1:3
        @test abs(f[i] / ref[i] - 1) < 3 * se[i]
        @test level[i] / ref[i] - 1 < -2 * se[i]
    end

    # The nodes multiply each factor by the ratio of the closure to the recursion, interpolated
    # from eight counts: against the closure itself at counts between them, within 2e-5 (measured
    # 1.1e-5 at most over five settings).
    g = Dict{Int, Any}()
    for K in (9 + 5, 3 * 9)
        f = PO.mahalanobis_regime_bias!(g, methods[2], lam, K, 5, PreCentred(),
                                        ExactDebias(), GaussianLevelRecursion())
        @test isapprox(f, PO.level_closure_factors((methods[2],), lam, K, 5)[1];
                       rtol = 2e-5)
    end

    # The estimator fits with the closure, and the multiplier is finite.
    X = randn(StableRNG(1727), 60, 4)
    ce = RegimeAdjustedExpWeightedCovariance(; decay = lam,
                                             regime_target = MahalanobisTarget(;
                                                                               recursion = GaussianLevelRecursion()))
    S = cov(ce, X)
    @test all(isfinite, S) && issymmetric(S)
end
