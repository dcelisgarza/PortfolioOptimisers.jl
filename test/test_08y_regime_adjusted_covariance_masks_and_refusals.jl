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

@testset "the two masks blank what they should" begin
    rng = StableRNG(8903)
    X = randn(rng, 40, 4) .* 0.02
    ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3, regime_min_obs = 2)

    # An asset that never lists is NaN in its own row and column, and nowhere else.
    active = trues(size(X))
    active[:, 4] .= false
    sigma = cov(ce, X; active_mask = active)
    @test all(isnan, sigma[4, :])
    @test all(isnan, sigma[:, 4])
    @test all(isfinite, sigma[1:3, 1:3])
    @test all(isnan, cor(ce, X; active_mask = active)[4, :])

    # An asset below the warm-up is blanked the same way.
    short = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 200,
                                                regime_min_obs = 2)
    @test all(isnan, cov(short, X))

    # A whole column of NaN returns is the same case as an asset that never lists.
    Xn = copy(X)
    Xn[:, 2] .= NaN
    @test all(isnan, cov(ce, Xn)[2, :])
    @test all(isfinite, cov(ce, Xn)[[1, 3, 4], [1, 3, 4]])

    # The estimation mask moves the regime multiplier and leaves the recursion alone.
    est = trues(size(X))
    est[:, 1] .= false
    masked = cov(ce, X; estimation_mask = est)
    @test !isapprox(masked, cov(ce, X))
    # Both are the same matrix up to the scalar multiplier the mask changes.
    ratio = masked ./ cov(ce, X)
    @test isapprox(ratio, fill(ratio[1, 1], size(ratio)))
end

@testset "the regime adjustment turns off, and it clamps" begin
    rng = StableRNG(8904)
    X = randn(rng, 60, 3) .* 0.02
    X[45:end, :] .*= 5.0

    plain = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                                regime_method = nothing)
    # No regime state advances, so the answer is the plain exponentially weighted recursion,
    # which is what an unreachable `regime_min_obs` also gives.
    unreachable = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                                      regime_min_obs = 10_000)
    @test isequal(cov(plain, X), cov(unreachable, X))

    # The clamp bites on a loud sample, and it is the only difference between the two.
    unclamped = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                                    regime_min_obs = 2,
                                                    regime_lohi_mult = nothing)
    clamped = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                                  regime_min_obs = 2,
                                                  regime_lohi_mult = (0.7, 1.6))
    factor = sqrt(cov(unclamped, X)[1, 1] / cov(plain, X)[1, 1])
    expected = cov(plain, X) .* clamp(factor, 0.7, 1.6)^2
    @test isapprox(cov(clamped, X), expected; rtol = 1e-12)
    # The correlation does not read the multiplier at all.
    @test isapprox(cor(clamped, X), cor(unclamped, X))
end

@testset "the portfolio target reads its weights" begin
    rng = StableRNG(8905)
    X = randn(rng, 40, 3) .* 0.02
    X[30:end, :] .*= 3.0
    base = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                               regime_min_obs = 2)

    one_row = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                                  regime_min_obs = 2,
                                                  regime_target = PO.PortfolioTarget(;
                                                                                     w = [0.2,
                                                                                          0.3,
                                                                                          0.5]))
    two_rows = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                                   regime_min_obs = 2,
                                                   regime_target = PO.PortfolioTarget(;
                                                                                      w = [0.2 0.3 0.5;
                                                                                           0.5 0.3 0.2]))
    # Named weights answer, and they are not the inverse-volatility direction.
    @test all(isfinite, cov(one_row, X))
    @test !isapprox(cov(one_row, X), cov(base, X))
    @test !isapprox(cov(two_rows, X), cov(one_row, X))

    # A row scaled by a constant names the same direction, because the rows are normalised.
    scaled = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                                 regime_min_obs = 2,
                                                 regime_target = PO.PortfolioTarget(;
                                                                                    w = [2.0,
                                                                                         3.0,
                                                                                         5.0]))
    @test isapprox(cov(scaled, X), cov(one_row, X))

    # The weights meet the universe at the fit, so the fit is what refuses a wrong shape.
    wrong = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                                regime_min_obs = 2,
                                                regime_target = PO.PortfolioTarget(;
                                                                                   w = [0.5,
                                                                                        0.5]))
    @test_throws DimensionMismatch cov(wrong, X)
    negative = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                                   regime_min_obs = 2,
                                                   regime_target = PO.PortfolioTarget(;
                                                                                      w = [-0.5,
                                                                                           0.5,
                                                                                           1.0]))
    @test_throws DomainError cov(negative, X)

    # Each target states how many active assets its statistic needs.
    @test PO.min_active_assets(PO.MahalanobisTarget()) == 2
    @test PO.min_active_assets(PO.DiagonalTarget()) == 1
    @test PO.min_active_assets(PO.PortfolioTarget()) == 1
end

# A regime method and a regime target of the caller's own, implemented by the two `# Interfaces`
# sections (#397).
struct MyRegimeMethod397c <: PO.RegimeAdjustedMethod end
PO.regime_multiplier(::MyRegimeMethod397c, s::Number) = sqrt(max(s, 0))
function PO.get_regime_state(::MyRegimeMethod397c, ::PO.RegimeAdjustedTarget,
                             stats::AbstractVector, n::Integer, ::Number)
    return stats ./ n
end
struct MyTarget397 <: PO.RegimeAdjustedTarget end
function PO.regime_statistic(::MyTarget397, X::AbstractVector, C::AbstractMatrix,
                             ::AbstractVector{<:Integer}, min_val::Number)
    return [sum(abs2, X ./ sqrt.(max.(diag(C), min_val)))]
end
@testset "a method and a target of the caller's own (#397)" begin
    X = [0.01 -0.02; -0.015 0.03; 0.02 -0.01; -0.005 0.012; 0.008 -0.02; -0.02 0.03]
    kw = (; decay = 0.9, min_obs = 2, regime_min_obs = 1, debias = nothing)
    # The method answers what the root mean square answers, on every library target.
    for target in (PortfolioTarget(), DiagonalTarget())
        @test cov(RegimeAdjustedExpWeightedCovariance(;
                                                      regime_method = MyRegimeMethod397c(),
                                                      regime_target = target, kw...), X) ≈
              cov(RegimeAdjustedExpWeightedCovariance(;
                                                      regime_method = RootMeanSquaredAdjusted(),
                                                      regime_target = target, kw...), X)
    end
    # The bias corrections read the moments of the library methods alone, so they refuse it.
    for debias in (ExactDebias(), LawDebias())
        @test_throws ArgumentError RegimeAdjustedExpWeightedCovariance(;
                                                                       regime_method = MyRegimeMethod397c(),
                                                                       debias = debias)
    end
    # The target answers what the diagonal target answers under the raw statistic.
    @test cov(RegimeAdjustedExpWeightedCovariance(;
                                                  regime_method = RootMeanSquaredAdjusted(),
                                                  regime_target = MyTarget397(), kw...),
              X) ≈ cov(RegimeAdjustedExpWeightedCovariance(;
                                                           regime_method = RootMeanSquaredAdjusted(),
                                                           regime_target = DiagonalTarget(), kw...),
                       X)
    @test PO.min_active_assets(MyTarget397()) == 1
    # A target of a caller's keeps no bias store. Under a debias the state names an empty one,
    # in the element type of the sample, and a fold leaves it empty. With no debias the state
    # holds none.
    mk_bias(db) = RegimeAdjustedExpWeightedCovariance(; merge(kw, (; debias = db))...,
                                                      regime_method = RootMeanSquaredAdjusted(),
                                                      regime_target = MyTarget397())
    for (T, db) in
        ((Float64, ExactDebias()), (Float32, ExactDebias()), (Float64, LawDebias()))
        st = partial_fit!(mk_bias(db), T.(X)).cache
        @test st.bias == T[]
        @test typeof(st.bias) == Vector{T}
    end
    @test isnothing(partial_fit!(mk_bias(nothing), X).cache.bias)
end
@testset "the estimator refuses what it cannot fit" begin
    rng = StableRNG(8906)
    X = randn(rng, 20, 3) .* 0.02
    ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3, regime_min_obs = 2)

    # The guard is the family's, not this verb's.
    @test_throws DomainError cov(ce, X; dims = 3)
    @test_throws DomainError cov(ce, X; dims = 0)
    @test_throws DomainError cor(ce, X; dims = 3)

    # A mask that does not cover the sample is refused rather than recycled.
    @test_throws DimensionMismatch cov(ce, X; active_mask = trues(19, 3))
    @test_throws DimensionMismatch cov(ce, X; estimation_mask = trues(20, 2))

    # A state fitted on another universe is refused.
    other = partial_fit!(RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 3,
                                                             regime_min_obs = 2),
                         randn(rng, 20, 2) .* 0.02)
    @test_throws DimensionMismatch partial_fit!(other, X)

    # The constructor's own domain.
    @test_throws DomainError RegimeAdjustedExpWeightedCovariance(; decay = 0.0)
    @test_throws DomainError RegimeAdjustedExpWeightedCovariance(; cor_decay = -0.5)
    @test_throws DomainError RegimeAdjustedExpWeightedCovariance(; hac_lags = 0)
    @test_throws DomainError RegimeAdjustedExpWeightedCovariance(; min_obs = 0)
    @test_throws DomainError RegimeAdjustedExpWeightedCovariance(; regime_min_obs = 0)
    # `regime_decay` weighs an exponentially weighted recursion: at one the regime state never
    # leaves its first statistic, and outside `(0, 1)` the weights are not weights (#397).
    @test_throws DomainError RegimeAdjustedExpWeightedCovariance(; regime_decay = 1.0)
    @test_throws DomainError RegimeAdjustedExpWeightedCovariance(; regime_decay = 2.0)
    @test_throws DomainError RegimeAdjustedExpWeightedCovariance(;
                                                                 regime_lohi_mult = (1.6,
                                                                                     0.7))
    @test_throws DomainError RegimeAdjustedExpWeightedCovariance(;
                                                                 regime_lohi_mult = (0.0,
                                                                                     1.6))

    # A `cor_decay` equal to `decay` states the same recursion in two places, so it takes the
    # single covariance path and answers what `nothing` answers.
    same = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay = 0.9, min_obs = 3,
                                               regime_min_obs = 2)
    @test !PO.has_separate_cor_decay(same)
    @test isequal(cov(same, X), cov(ce, X))
    @test PO.has_separate_cor_decay(RegimeAdjustedExpWeightedCovariance(; decay = 0.9,
                                                                        cor_decay = 0.95))
end

#=
The branches a well-behaved sample never reaches.

Every line below is a refusal, a reset or a shape the ordinary fits above walk past: a block that
does not factorise, a direction that keeps no weight, a variance that never leaves zero, an asset
that delists while the correlation runs at its own decay, and the two mask paths that only a
`dims = 2` call or a one-observation fold takes. They are the whole of this file's uncovered
lines, and each one is driven here on purpose.
=#
@testset "the refusals and the resets" begin
    # ------------------------------------------------ the guarded factorisation

    # A singular block does not factorise plainly, and the first ridge repairs it.
    singular = [1.0 1.0; 1.0 1.0]
    @test isnothing(PO.safe_regime_cholesky(singular, 1e-12, 3, 10)) == false
    @test LinearAlgebra.issuccess(PO.safe_regime_cholesky(singular, 1e-12, 3, 10))

    # A zero diagonal sends the scale to the largest absolute entry, and an indefinite block
    # survives no ridge, so the helper refuses rather than throws.
    indefinite = [0.0 1.0; 1.0 0.0]
    @test isnothing(PO.safe_regime_cholesky(indefinite, 1e-12, 3, 10))

    # The Mahalanobis statistic passes that refusal on rather than raising.
    @test isnothing(PO.regime_statistic(PO.MahalanobisTarget(), [0.1, -0.2], indefinite,
                                        [1, 2], 1e-12))

    # A portfolio row that keeps no weight over the contributing assets is dropped, and a target
    # whose every row is dropped refuses.
    C = [4.0e-4 1.0e-4; 1.0e-4 9.0e-4]
    empty_rows = PO.PortfolioTarget(; w = [0.0 0.0 1.0])
    @test isnothing(PO.regime_statistic(empty_rows, [0.01, -0.02], C, [1, 2], 1e-12))

    # ------------------------------------------------ the separate correlation path

    rng = StableRNG(8907)
    sep(; kwargs...) = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay = 0.95,
                                                           min_obs = 2, regime_min_obs = 2,
                                                           kwargs...)

    # A sample of zeros never lifts a variance off zero, so the correlation rebuild finds no
    # active block and the covariance stays at its seed.
    @test all(iszero, cov(sep(), zeros(6, 3)))

    # A sample below the numerical floor lifts the variance off zero and leaves the correlation
    # state's diagonal at it, so the rebuild stops one step later than the case above. The
    # read-out then reports the variance alone, with no correlation to carry off the diagonal.
    # The returns are taken as deviations from zero: an estimated location would remove the
    # constant sample whole.
    tiny = cov(sep(; centring = PreCentred()), fill(1.0e-9, 6, 3))
    @test all(>(0), LinearAlgebra.diag(tiny))
    @test all(iszero, tiny - LinearAlgebra.Diagonal(tiny))

    # A sample of nothing but `NaN` leaves every asset uncounted, so the read-out has no active
    # block at all and blanks the whole matrix.
    @test all(isnan, cov(sep(), fill(NaN, 6, 3)))

    # A constant asset beside active ones reports the variance 0, not `min_val`: the report
    # scales the correlation by the volatilities and floors no variance before it (#1383).
    Xc = 0.01 .* randn(StableRNG(1383), 40, 3)
    Xc[:, 3] .= 0
    for centring in (PreCentred(), EstimatedCentring())
        Sc = cov(sep(; centring = centring), Xc)
        @test all(iszero, view(Sc, 3, :)) && all(iszero, view(Sc, :, 3))
        @test all(>(0), view(LinearAlgebra.diag(Sc), 1:2))
    end

    # An asset that delists mid-sample has its variance and its correlation state reset, which
    # is the branch the single-recursion path does not carry.
    X = randn(rng, 30, 3) .* 0.02
    active = trues(size(X))
    active[20:end, 3] .= false
    delisted = cov(sep(), X; active_mask = active)
    @test all(isnan, delisted[3, :])
    @test all(isfinite, delisted[1:2, 1:2])

    # ------------------------------------------------ the regime statistic refuses in a fit

    # The estimation mask keeps one asset, and the weights put every unit on the other, so no
    # row of the direction survives and no observation advances the regime state.
    est = trues(size(X))
    est[:, 1] .= false
    est[:, 3] .= false
    zeroed = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                 regime_min_obs = 2,
                                                 regime_target = PO.PortfolioTarget(;
                                                                                    w = [1.0,
                                                                                         0.0,
                                                                                         0.0]))
    inert = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 2,
                                                regime_min_obs = 10_000,
                                                regime_target = PO.PortfolioTarget(;
                                                                                   w = [1.0,
                                                                                        0.0,
                                                                                        0.0]))
    @test isequal(cov(zeroed, X; estimation_mask = est),
                  cov(inert, X; estimation_mask = est))

    # ------------------------------------------------ the two mask paths

    ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 2, regime_min_obs = 2)

    # A mask along `dims = 2` is sliced by column, which is the orientation the row path skips.
    @test isequal(cov(ce, permutedims(X); dims = 2, active_mask = permutedims(active),
                      estimation_mask = permutedims(est)),
                  cov(ce, X; active_mask = active, estimation_mask = est))

    # A one-observation fold carries its own masks, one vector at a time.
    folded = foldl((c, i) -> partial_fit!(c, view(X, i, :);
                                          active_mask = view(active, i, :),
                                          estimation_mask = view(est, i, :)), axes(X, 1);
                   init = ce)
    @test isequal(cov(folded), cov(ce, X; active_mask = active, estimation_mask = est))
end

@testset "a holiday holds every entry of its asset on the path with one decay" begin
    # Issue #1420 and ADR 0181 (amendment of 2026-09-29). A holiday carries no information about
    # the entries of its asset, so the state and the weight of each pair that contains it hold.
    # Two equal assets and five holidays of the second, while the first returns zero: the pair
    # holds its covariance and the variance of asset 1 falls, so the entries imply a
    # correlation above one. The report restores the nearest positive semidefinite
    # correlation, which is one, and keeps the variances.
    r = [0.02, -0.01, 0.015, -0.02, 0.01, 0.03, -0.025, 0.02]
    Xh = vcat(hcat(r, r), [zeros(5) fill(NaN, 5)])
    ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.7, min_obs = 1,
                                             centring = PreCentred(),
                                             pair_variance = OwnRowVariance())
    st = partial_fit!(ce, Xh).cache
    short = partial_fit!(RegimeAdjustedExpWeightedCovariance(; decay = 0.7, min_obs = 1,
                                                             centring = PreCentred()),
                         Xh[1:8, :]).cache
    @test st.covariance[:, 2] == short.covariance[:, 2]
    @test st.weight[:, 2] == short.weight[:, 2]
    P = st.covariance ./ st.weight
    @test P[1, 2] / sqrt(P[1, 1] * P[2, 2]) > 2
    sh = cov(ce, Xh)
    @test isapprox(sh[1, 2] / sqrt(sh[1, 1] * sh[2, 2]), 1; rtol = 1e-12)
    @test minimum(eigvals(Symmetric(sh))) > -1e-14 * maximum(abs, sh)
    # Under the shared rows the pair is one before any repair (#3005).
    cr = RegimeAdjustedExpWeightedCovariance(; decay = 0.7, min_obs = 1,
                                             centring = PreCentred())
    R = PO.regime_adjusted_covariance(partial_fit!(cr, Xh).cache, cr; repair = false)
    @test isapprox(R[1, 2] / sqrt(R[1, 1] * R[2, 2]), 1; rtol = 1e-12)

    # The report is positive semidefinite for every pattern of holidays, under each rule of the
    # pairs.
    rng = StableRNG(1343)
    worst = Inf
    for k in 1:100
        rule = isodd(k) ? OwnRowVariance() : SharedRowVariance()
        T, N = rand(rng, 10:40), rand(rng, 2:5)
        X = randn(rng, T, N) / 100
        X[rand(rng, T, N) .< 0.3] .= NaN
        S = cov(RegimeAdjustedExpWeightedCovariance(; decay = 0.9, min_obs = 1,
                                                    pair_variance = rule), X)
        f = findall(isfinite, LinearAlgebra.diag(S))
        length(f) < 2 && continue
        m = maximum(abs, S[f, f])
        iszero(m) || (worst = min(worst, minimum(eigvals(Symmetric(S[f, f]))) / m))
    end
    @test worst > -1e-14
end

@testset "a holiday holds every entry of its asset on the separate path" begin
    # Issue #1420 and ADR 0181 (amendment of 2026-09-29). The separate `cor_decay` path takes
    # the same step on its correlation state and its weight. Two equal assets and five holidays
    # of the second, at which the first has a zero deviation: every entry of the second asset
    # holds, and the report restores a correlation of one.
    r = [0.02, -0.01, 0.015, -0.02, 0.01, 0.03, -0.025, 0.02]
    Xh = vcat(hcat(r, r), [zeros(5) fill(NaN, 5)])
    function mk(rule = OwnRowVariance())
        return RegimeAdjustedExpWeightedCovariance(; decay = 0.7, cor_decay = 0.9,
                                                   min_obs = 1, centring = PreCentred(),
                                                   pair_variance = rule)
    end
    ce = mk()
    @test PO.has_separate_cor_decay(ce)
    st = partial_fit!(ce, Xh).cache
    short = partial_fit!(mk(), Xh[1:8, :]).cache
    @test st.cor_state[:, 2] == short.cor_state[:, 2]
    @test st.cor_weight[:, 2] == short.cor_weight[:, 2]
    @test isnothing(st.weight)
    @test isapprox(cor(ce, Xh)[1, 2], 1; rtol = 1e-12)
    # Under the shared rows the pair is one before any repair (#3005).
    cr = mk(SharedRowVariance())
    R = PO.regime_adjusted_covariance(partial_fit!(cr, Xh).cache, cr; repair = false)
    @test isapprox(R[1, 2] / sqrt(R[1, 1] * R[2, 2]), 1; rtol = 1e-12)

    # The report is positive semidefinite for every pattern of holidays, under each rule of the
    # pairs. Before #1346 these panels gave a smallest eigenvalue of -0.1075 times the largest
    # entry.
    rng = StableRNG(7)
    worst_cov = Inf
    for k in 1:200
        rule = isodd(k) ? OwnRowVariance() : SharedRowVariance()
        T, N = rand(rng, 20:60), rand(rng, 3:5)
        X = randn(rng, T, N) / 100
        X[rand(rng, T, N) .< 0.3] .= NaN
        ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay = 0.97,
                                                 min_obs = 1, pair_variance = rule)
        s = cov(ce, X)
        if all(isfinite, s)
            worst_cov = min(worst_cov, minimum(eigvals(Symmetric(s))) / maximum(abs, s))
        end
    end
    @test worst_cov > -1e-14
end

@testset "the update keeps every state exactly symmetric, so no read symmetrises (#2529)" begin
    # A panel with every gap that the update meets: a late listing, a delisting, an inactive
    # spell with a return after it, holidays of one and of two assets on one row, and a zero
    # return. Entries `(i, j)` and `(j, i)` are one number after each row, under every centring,
    # on both paths, with and without HAC, and under each rule of its volatility.
    # So the reads are exactly symmetric, and none of them symmetrises a block.
    T, N = 80, 6
    X = 0.01 .* randn(StableRNG(2529), T, N) .+ 0.002
    A = trues(T, N)
    A[1:12, 4] .= false
    A[50:end, 5] .= false
    A[30:41, 6] .= false
    X[.!A] .= NaN
    X[20, 2] = NaN
    X[33, 1] = NaN
    X[60, 2:3] .= NaN
    X[44, 1] = 0.0
    symmetric(m) = !isa(m, AbstractMatrix) || isequal(m, permutedims(m))
    hacs = ((; hac_lags = nothing), (; hac_lags = 2),
            (; hac_lags = 3, hac_vol = VolatilityBeforeUpdate()))
    for centring in (PreCentred(), ZeroStartCentring(), EstimatedCentring()),
        cor_decay in (nothing, 0.95), hac in hacs

        ce = RegimeAdjustedExpWeightedCovariance(; decay = 0.9, cor_decay = cor_decay,
                                                 min_obs = 3, regime_min_obs = 2,
                                                 centring = centring, hac...)
        exact = true
        for t in axes(X, 1)
            ce = partial_fit!(ce, view(X, t, :); active_mask = view(A, t, :))
            c = ce.cache
            exact &= all(symmetric(getfield(c, f)) for f in fieldnames(typeof(c)))
            for h in filter(!isnothing, (c.hac, c.hac_variance))
                exact &= symmetric(h.total) && symmetric(h.weight)
            end
            idx = findall(c.active)
            reads = Any[PO.regime_adjusted_covariance(c, ce; repair = false),
                        PO.regime_adjusted_covariance(c, ce),
                        PO.regime_covariance_block(c, ce, idx)]
            if PO.has_separate_cor_decay(ce) && !isempty(idx)
                push!(reads,
                      PO.pair_weighted_correlation(PO.reported_pairs(nothing,
                                                                     ce.pair_variance,
                                                                     c.cor_state,
                                                                     c.cor_weight, c.shared,
                                                                     idx)..., ce.min_val))
            end
            exact &= all(symmetric, reads)
        end
        @test exact
    end
end

@testset "The Mahalanobis target takes a rule for an indefinite block (#2907)" begin
    # Eight assets at a correlation of 0.9 decorrelate at row 301, while asset 8 is on a
    # holiday for 60 rows. Its held pairs make the block indefinite. The default passes the
    # block to the ridges, and a block that no ridge factorises takes no regime update. The
    # clip of the report scores every row.
    t = PO.MahalanobisTarget()
    @test t.indefinite === ScoreIndefiniteBlock() && t.tries == 3 && t.step == 10
    @test_throws DomainError PO.MahalanobisTarget(; tries = 0)
    @test_throws DomainError PO.MahalanobisTarget(; step = 1)
    @test_throws DomainError PO.MahalanobisTarget(; step = Inf)
    nobs = Dict{Any, Int}()
    for rule in (ScoreIndefiniteBlock(), ClipIndefiniteBlock())
        nobs[rule] = 0
        for seed in 1:3
            rng = StableRNG(seed)
            C = fill(0.9, 8, 8)
            C[LinearAlgebra.diagind(C)] .= 1
            X = vcat(randn(rng, 300, 8) * LinearAlgebra.cholesky(C).U, randn(rng, 300, 8))
            X[301:360, 8] .= NaN
            ce = RegimeAdjustedExpWeightedCovariance(; decay = exp2(-1 / 20),
                                                     regime_lohi_mult = nothing,
                                                     regime_target = PO.MahalanobisTarget(;
                                                                                          indefinite = rule))
            nobs[rule] += partial_fit!(ce, X).cache.n_regime_obs
        end
    end
    @test nobs[ScoreIndefiniteBlock()] < nobs[ClipIndefiniteBlock()]
end
