#=
Inference on the Sharpe ratio: the Probabilistic Sharpe Ratio, the Minimum Track Record
Length, the expected maximum Sharpe ratio of a search, the Deflated Sharpe Ratio, the
implied number of independent trials, and the counts of the effective number of trials.

The pinned values of the panel below were computed independently in double precision from the
closed forms, with the same sample moments: the Sharpe ratio reads the corrected standard
deviation, and the skewness and the kurtosis read the biased central moments. Every value
agrees to about 1e-15.

The numerical examples of the two sources are pinned too:

  - `sharpe_stderr`, section 3: a monthly record of two years with SR = 0.458, skewness
    -2.448 and kurtosis 10.164 gives PSR(0) = 0.913, 0.982 under normal moments, and 0.953
    with three years.
  - `bailey2014deflated`, section "A numerical example": 100 trials with an annualised
    variance of 0.5 give SR_0 = 0.1132 per day (1.7894 annualised), and a selected series of
    1250 days with SR = 2.5 annualised, skewness -3 and kurtosis 10 gives DSR = 0.9004.
=#

# Deterministic data, so the panel is the same in any language.
function sr_panel()
    t = collect(1.0:500.0)
    x = 0.0008 .+ 0.01 .* (exp.(0.5 .* sin.(0.7 .* t .^ 1.5)) .- 1)
    y = 0.0003 .+ 0.012 .* cos.(1.3 .* t) .+ 0.004 .* sin.(0.11 .* t) .^ 3
    X = hcat(x, y, copy(x), copy(y), fill(0.001, 500))
    # Column 3 misses every third observation, column 4 keeps two observations, and
    # column 5 is constant.
    X[1:3:end, 3] .= NaN
    X[3:end, 4] .= NaN
    srs = 0.02 .+ 0.05 .* sin.((1:60) .* 0.9)
    return x, y, X, srs
end

@testset "expected_max_sharpe_ratio: the approximation and its floor" begin
    @test isapprox(expected_max_sharpe_ratio(2, 0.5, 0.0), 0.25987767214029694;
                   rtol = 1e-13)
    @test isapprox(expected_max_sharpe_ratio(10, 0.5, 0.3), 1.087299150672875; rtol = 1e-13)
    @test isapprox(expected_max_sharpe_ratio(25.7, 0.5), 1.004419945164259; rtol = 1e-13)
    @test isapprox(expected_max_sharpe_ratio(1000, 0.05, -0.1), 0.06275607568263616;
                   rtol = 1e-12)
    @test isapprox(expected_max_sharpe_ratio(1.5, 1.0), 0.21588797092618767; rtol = 1e-13)
    # The example of the source.
    @test isapprox(expected_max_sharpe_ratio(100, 1.0), 2.5306; atol = 5e-5)
    @test isapprox(expected_max_sharpe_ratio(100, sqrt(0.5 / 250)), 0.1132; atol = 5e-5)
    @test isapprox(expected_max_sharpe_ratio(100, sqrt(0.5 / 250)) * sqrt(250), 1.7894;
                   atol = 5e-5)
    # One trial, or trials with no dispersion, leave no selection to correct for.
    @test expected_max_sharpe_ratio(1, 0.5) == 0
    @test expected_max_sharpe_ratio(50, 0.0) == 0
    @test expected_max_sharpe_ratio(1, 0.5, 0.2) == 0.2
    @test expected_max_sharpe_ratio(50, 0.0, 0.2) == 0.2
    # The benchmark grows with the trials, scales with the dispersion and shifts with the mean.
    @test expected_max_sharpe_ratio(100, 0.5) > expected_max_sharpe_ratio(10, 0.5)
    @test isapprox(expected_max_sharpe_ratio(10, 1.0) / 2,
                   expected_max_sharpe_ratio(10, 0.5))
    @test isapprox(expected_max_sharpe_ratio(10, 0.5, 0.3) -
                   expected_max_sharpe_ratio(10, 0.5), 0.3)
    @test expected_max_sharpe_ratio(25, 0.5) <
          expected_max_sharpe_ratio(25.7, 0.5) <
          expected_max_sharpe_ratio(26, 0.5)
    @test expected_max_sharpe_ratio(10.0, 0.5) == expected_max_sharpe_ratio(10, 0.5)
    #=
    The maximum of N >= 1 draws is at least one draw, so its expectation is at least the
    mean. The approximation falls below the mean for N < 1.2836: at N = 1.1 it gives
    -0.3176 sigma, and the exact expectation of the maximum of 1.1 standard normal draws,
    the integral of x N Phi(x)^(N - 1) phi(x), is +0.0848. The floor answers 0, which is
    nearer the truth. Above the crossing the floor does not act.
    =#
    for n in (1.01, 1.1, 1.2, 1.28)
        @test expected_max_sharpe_ratio(n, 1.0, 0.1) == 0.1
    end
    @test expected_max_sharpe_ratio(1.29, 1.0) > 0
    # The types follow the arguments.
    @test expected_max_sharpe_ratio(10, 0.5f0) isa Float32
    @test expected_max_sharpe_ratio(big(10), big(0.5)) isa BigFloat
    #=
    The upper quantiles keep the tail probability `1/N`. In `Float32`, `1 - 1/N` loses
    about 1.3 % of `1/N` at `N = 1e6`, and it rounds to one from `N = 2^25`, where its
    quantile is `Inf`. In `Float64` it rounds to one from `N = 2^54`. The count is a
    `Float32` in the `Float32` cases, because a `Float64` count widens the arithmetic to
    `Float64`. The reference value is the `BigFloat` evaluation.
    =#
    for (n, sigma, rtol) in
        ((1.0f6, 1.0f0, 1e-5), (1.0f8, 1.0f0, 1e-5), (1e12, 1.0, 1e-12),
         (1e17, 1.0, 1e-12))
        sr = expected_max_sharpe_ratio(n, sigma)
        @test sr isa typeof(sigma)
        @test isfinite(sr)
        @test isapprox(sr, expected_max_sharpe_ratio(big(n), big(1.0)); rtol = rtol)
    end
    @test_throws DomainError expected_max_sharpe_ratio(0, 0.5)
    @test_throws DomainError expected_max_sharpe_ratio(0.5, 0.5)
    @test_throws DomainError expected_max_sharpe_ratio(Inf, 0.5)
    @test_throws DomainError expected_max_sharpe_ratio(NaN, 0.5)
    @test_throws DomainError expected_max_sharpe_ratio(10, -0.1)
    @test_throws DomainError expected_max_sharpe_ratio(10, NaN)
    @test_throws DomainError expected_max_sharpe_ratio(10, Inf)
    @test_throws PortfolioOptimisers.IsNonFiniteError expected_max_sharpe_ratio(10, 0.5,
                                                                                NaN)
end

@testset "probabilistic_sharpe_ratio: the pinned panel" begin
    x, y, X, srs = sr_panel()
    pins = Dict((0.0, 0.0) => [1.0, 0.7951196594394141, 0.9999999996952144],
                (0.05, 0.0) =>
                    [0.9999999999996273, 0.38495975967961193, 0.9999999128061138],
                (0.0, 0.0005) =>
                    [0.9999998215083528, 0.3275220081716762, 0.9997283490346746],
                (-0.02, 0.0002) =>
                    [0.9999999999999671, 0.7771742228846319, 0.9999999768922784])
    for ((b, r), v) in pins
        psr = probabilistic_sharpe_ratio(X; bsr = b, rf = r)
        @test length(psr) == 5
        @test isapprox(psr[1:3], v; rtol = 1e-12)
        # Two observations and a constant series have no defined ratio.
        @test all(isnan, psr[4:5])
        # The matrix method is the vector method on each column without its `NaN` entries.
        for j in 1:5
            c = filter(!isnan, X[:, j])
            @test isequal(psr[j], probabilistic_sharpe_ratio(c; bsr = b, rf = r))
        end
        @test psr[1] == probabilistic_sharpe_ratio(x; bsr = b, rf = r)
    end
    # The risk-free rate enters through the excess mean.
    @test isapprox(probabilistic_sharpe_ratio(y; rf = 0.0005),
                   probabilistic_sharpe_ratio(y .- 0.0005))
    # A higher benchmark is harder to clear.
    @test probabilistic_sharpe_ratio(y; bsr = 0.05) < probabilistic_sharpe_ratio(y)
    # A zero Sharpe ratio is a valid input, and it meets a zero benchmark with probability 1/2.
    @test probabilistic_sharpe_ratio([-0.01, 0.0, 0.01]) == 0.5
end

@testset "probabilistic_sharpe_ratio: the examples of the sources" begin
    #=
    The PSR of the first source, from its moments. `sharpe_ratio_variance_factor` takes the
    EXCESS kurtosis, so the raw 10.164 enters as 7.164.
    =#
    Phi(z) = PortfolioOptimisers.Distributions.cdf(PortfolioOptimisers.Distributions.Normal(),
                                                   z)
    psr(sr, n, g3, g4) = Phi(sr * sqrt(n - 1) /
                             sqrt(PortfolioOptimisers.sharpe_ratio_variance_factor(sr, g3,
                                                                                   g4 - 3)))
    @test isapprox(psr(0.458, 24, -2.448, 10.164), 0.913; atol = 5e-4)
    @test isapprox(psr(0.458, 24, 0.0, 3.0), 0.982; atol = 5e-4)
    @test isapprox(psr(0.458, 36, -2.448, 10.164), 0.953; atol = 1e-3)
    #=
    The example of the second source on a series. Skewness -3 and kurtosis 10 lie on the
    bound kurtosis = skewness^2 + 1, which only a distribution on two points reaches, so
    the series has two values: 105 of one and 1145 of the other come within 0.004 of both
    moments. Standardised and shifted, its Sharpe ratio is 2.5 / sqrt(250) per day.
    =#
    base = vcat(zeros(105), ones(1145))
    two = (base .- mean(base)) ./ std(base) .+ 2.5 / sqrt(250)
    @test isapprox(skewness(two), -3; atol = 1e-3)
    @test isapprox(kurtosis(two) + 3, 10; atol = 1e-2)
    sr0 = expected_max_sharpe_ratio(100, sqrt(0.5 / 250))
    @test isapprox(probabilistic_sharpe_ratio(two; bsr = sr0), 0.900405293333958;
                   rtol = 1e-12)
    @test isapprox(probabilistic_sharpe_ratio(two; bsr = sr0), 0.9004; atol = 5e-5)
end

@testset "probabilistic_sharpe_ratio: an undefined ratio is NaN" begin
    for x in (Float64[], [0.01], [0.01, 0.02], [NaN, NaN, NaN], [NaN, 0.01, NaN],
              [0.01, NaN, 0.02], [0.0, 0.0, 0.0], fill(0.001, 250), fill(1e-7, 250),
              fill(100.0, 250))
        @test isnan(probabilistic_sharpe_ratio(x))
    end
    for n in 0:2
        @test all(isnan, probabilistic_sharpe_ratio(zeros(n, 3)))
    end
    # A matrix with no columns gives an empty vector of the type of a value, not of `Any`.
    @test probabilistic_sharpe_ratio(zeros(5, 0)) isa Vector{Float64}
    @test isempty(probabilistic_sharpe_ratio(zeros(5, 0)))
    @test minimum_track_record_length(zeros(Float32, 5, 0); alpha = 0.05f0) isa
          Vector{Float32}
    @test deflated_sharpe_ratio(zeros(5, 0), [0.1, 0.2]) isa Vector{Float64}
    # A series with a very small but real dispersion keeps its value.
    quiet = 1e-8 .* sin.(1:250) .+ 1e-9
    @test 0 <= probabilistic_sharpe_ratio(quiet) <= 1
    @test_throws PortfolioOptimisers.IsNonFiniteError probabilistic_sharpe_ratio(quiet;
                                                                                 bsr = Inf)
    @test_throws PortfolioOptimisers.IsNonFiniteError probabilistic_sharpe_ratio(quiet;
                                                                                 rf = NaN)
end

@testset "#3071: a series that is constant to round-off has no Sharpe ratio" begin
    PO = PortfolioOptimisers
    # Two values one unit in the last place apart. The standard deviation is round-off, and
    # the Sharpe ratio over it read 7.8e15, so the probability read 1.
    a, b = 0.3 / 1000, (0.1 + 0.2) / 1000
    @test b == nextfloat(a)
    x = [isodd(t) ? a : b for t in 1:250]
    @test std(x) > 0
    a32 = 3.0f-4
    x32 = [isodd(t) ? a32 : nextfloat(a32) for t in 1:250]
    xb = [isodd(t) ? big(a) : nextfloat(big(a)) for t in 1:250]
    for y in (x, -x, x32, xb, vcat(x, NaN))
        T, sr, v = PO.sharpe_ratio_moments(y, 0)
        @test T == 250
        @test isnan(sr) && isnan(v)
        @test isnan(probabilistic_sharpe_ratio(y))
        @test isnan(minimum_track_record_length(y))
        @test isnan(deflated_sharpe_ratio(y, [0.1, 0.2]))
    end
    @test probabilistic_sharpe_ratio(x32) isa Float32
    # A risk-free rate gives a constant series no spread.
    @test isnan(probabilistic_sharpe_ratio(x; rf = 1e-4))
    # The two values have a real spread in a wider type.
    @test isfinite(PO.sharpe_ratio_moments(big.(x), 0)[2])
    # A small spread that the data hold keeps its number.
    q = 1e-4 .+ 1e-9 .* randn(StableRNG(3071), 250)
    @test PO.sharpe_ratio_moments(q, 0)[2] ≈ mean(q) / std(q) rtol = 1e-12
    @test isfinite(minimum_track_record_length(q))
    # The matrix method drops the number of that column alone.
    p = probabilistic_sharpe_ratio([x q])
    @test isnan(p[1]) && p[2] ≈ probabilistic_sharpe_ratio(q)
end

# A rule of the user: a spread below a distance that the user states is constant.
struct ConstantBelowDistance{T} <: PortfolioOptimisers.AbstractConstantSeriesRule
    tol::T
end
function PortfolioOptimisers.is_round_off_spread(rule::ConstantBelowDistance, d::Number,
                                                 ::Number, ::Number, ::Integer)
    return d <= rule.tol
end

@testset "#3071: the rule of a constant series decides which series has a Sharpe ratio" begin
    PO = PortfolioOptimisers
    count = EntryCountRoundOff()
    rng = StableRNG(30_710)
    # Ordinary series. In `Float32` the bound that grows with the count of the entries reaches
    # them, and the default keeps the number of each.
    for (mu, sd, n) in ((0.0, 3e-4, 98_000),        # an index, 1-minute bars of one year
                        (1e-4, 5e-5, 2500),         # a treasury bill fund, daily, ten years
                        (0.0, 6.3e-6, 2500),        # the excess of an index fund, ten years
                        (0.0, 6.3e-6, 252)),        # the same, one year
        T in (Float64, Float32)

        x = T.(mu .+ sd .* randn(rng, n))
        m, s = PO.sample_mean_std(x, one(T))
        @test (m, s) == (mean(x), std(x; mean = mean(x)))
        @test isfinite(probabilistic_sharpe_ratio(x))
        reaches = T === Float32
        @test iszero(PO.sample_mean_std(x, one(T); constant = count)[2]) == reaches
        @test isnan(probabilistic_sharpe_ratio(x; constant = count)) == reaches
    end
    cash(T, g, n) = (p = T.(100 .* (1 + big(g)) .^ (0:n)); p[2:end] ./ p[1:(end - 1)] .- 1)
    for T in (Float64, Float32)
        # Cash whose returns come from its prices is constant under both rules, at any count.
        for n in (3, 12, 252, 2500), r in (PriceRatioRoundOff(), count)
            x = cash(T, 1e-4, n)
            @test isnan(probabilistic_sharpe_ratio(x; constant = r))
        end
        # A book that multiplies two cash accounts is constant under the second rule alone.
        h = T(11) .* cash(T, 1e-4, 252) .- T(10) .* cash(T, 2e-4, 252)
        srs = [0.1, 0.2]
        for f in (x -> probabilistic_sharpe_ratio(x; bsr = 0.1),
                  x -> minimum_track_record_length(x), x -> deflated_sharpe_ratio(x, srs))
            @test !isnan(f(h))
        end
        @test isnan(probabilistic_sharpe_ratio(h; constant = count))
        @test isnan(minimum_track_record_length(h; constant = count))
        @test isnan(deflated_sharpe_ratio(h, srs; constant = count))
        # The matrix methods give the rule to each column.
        H = [h T.(1e-2 .* randn(rng, 252))]
        for f in (probabilistic_sharpe_ratio, minimum_track_record_length,
                  (X; kw...) -> deflated_sharpe_ratio(X, srs; kw...))
            @test !any(isnan, f(H))
            @test isnan.(f(H; constant = count)) == [true, false]
        end
        # A rule of the user reads the largest deviation, and it can be wider than each preset.
        x = T[0.001, 0.00101, 0.001, 0.00101]
        rule = ConstantBelowDistance(T(1e-5))
        for r in (PriceRatioRoundOff(), count)
            @test isfinite(probabilistic_sharpe_ratio(x; constant = r))
        end
        @test isnan(probabilistic_sharpe_ratio(x; constant = rule))
        @test isfinite(probabilistic_sharpe_ratio(T(100) .* x; constant = rule))
    end
    # The two bounds, on each side.
    for T in (Float64, Float32)
        a, c, n = T(2)^-10, one(T), 1024
        b1 = eps(T) * (n * a + 3c)
        b2 = n * eps(T) * (a + c)
        @test b1 == 4 * eps(T)
        for (r, b) in ((PriceRatioRoundOff(), b1), (count, b2))
            @test PO.is_round_off_spread(r, b, a, c, n)
            @test !PO.is_round_off_spread(r, nextfloat(b), a, c, n)
            @test !PO.is_round_off_spread(r, T(NaN), a, c, n)
            # With no term of a difference, each rule is the bound of a series of data.
            b0 = n * eps(T) * a
            @test PO.is_round_off_spread(r, b0, a, zero(T), n)
            @test !PO.is_round_off_spread(r, nextfloat(b0), a, zero(T), n)
        end
        @test PO.is_round_off_spread(n * eps(T) * a, a, n)
        # The share of the largest entry stops at one half, from `1 / (2 eps)` entries on.
        k = Int(inv(2 * eps(T)))
        @test k * eps(T) == 1 // 2
        for m in (k, k + 1, 2k, 100k)
            for (r, b) in
                ((PriceRatioRoundOff(), a / 2 + 3 * eps(T)), (count, (a + c) / 2))
                @test PO.is_round_off_spread(r, b, a, c, m)
                @test !PO.is_round_off_spread(r, nextfloat(b), a, c, m)
            end
            @test PO.is_round_off_spread(a / 2, a, m)
            @test !PO.is_round_off_spread(nextfloat(a / 2), a, m)
        end
    end
    # A long series in a short type keeps its volatility. At 2000 entries the share of `Float16`
    # would be 1.95, and no entry is so far from the mean.
    x = Float16.(1e-2 .* randn(rng, 2000))
    m, s = PO.sample_mean_std(x, one(Float16))
    @test s == std(x; mean = m) > 0
    @test any(!iszero, PO.zero_round_off_spread!(x .- m, trues(2000), m, 2000))
    # An exact number type has no round-off, so only an exactly constant series is constant.
    @test !PO.is_round_off_spread(PriceRatioRoundOff(), 1 // 1000, 1 // 1, 1 // 1, 10)
    @test !PO.is_round_off_spread(count, 1 // 1000, 1 // 1, 1 // 1, 10)
    @test_throws TypeError probabilistic_sharpe_ratio([0.01, 0.02, 0.03]; constant = 1e-6)
end

@testset "probabilistic_sharpe_ratio: the type follows the data" begin
    _, y, _, _ = sr_panel()
    @test probabilistic_sharpe_ratio(y) isa Float64
    @test probabilistic_sharpe_ratio(Float32.(y)) isa Float32
    @test isapprox(probabilistic_sharpe_ratio(Float32.(y)), probabilistic_sharpe_ratio(y);
                   rtol = 1e-5)
    @test probabilistic_sharpe_ratio(big.(y)) isa BigFloat
    @test isapprox(probabilistic_sharpe_ratio(big.(y)), probabilistic_sharpe_ratio(y);
                   rtol = 1e-12)
end

@testset "minimum_track_record_length" begin
    x, y, X, _ = sr_panel()
    PO = PortfolioOptimisers
    # At the length, the Probabilistic Sharpe Ratio of the same moments is 1 - alpha.
    for (b, a) in ((0.0, 0.05), (0.01, 0.05), (0.02, 0.1), (0.0, 0.01))
        n = minimum_track_record_length(y; bsr = b, alpha = a)
        _, sr, v = PO.sharpe_ratio_moments(y, 0)
        z = (sr - b) * sqrt(n - 1) / sqrt(v)
        @test isapprox(PO.Distributions.cdf(PO.Distributions.Normal(), z), 1 - a)
    end
    #=
    The example of the first source, under daily normal returns: an annualised Sharpe
    ratio of 2 needs 2.73 years to exceed 1 at 95 %. Skewness 0 and kurtosis 3 make the
    variance factor 1 + SR^2 / 2.
    =#
    sr, b = 2 / sqrt(252), 1 / sqrt(252)
    v = PO.sharpe_ratio_variance_factor(sr, 0, 0)
    z = PO.Distributions.quantile(PO.Distributions.Normal(), 0.95)
    @test isapprox((1 + v * (z / (sr - b))^2) / 252, 2.73; atol = 5e-3)
    # A Sharpe ratio at or below the benchmark never clears it.
    _, sry, _ = PO.sharpe_ratio_moments(y, 0)
    @test minimum_track_record_length(y; bsr = sry) == Inf
    @test minimum_track_record_length(y; bsr = 0.5) == Inf
    # The length rises with the benchmark and with the confidence.
    @test minimum_track_record_length(y; bsr = 0.01) > minimum_track_record_length(y)
    @test minimum_track_record_length(y; alpha = 0.01) > minimum_track_record_length(y)
    # The risk-free rate enters through the excess mean.
    @test isapprox(minimum_track_record_length(y; rf = 0.0001),
                   minimum_track_record_length(y .- 0.0001))
    # The matrix method is the vector method on each column.
    n = minimum_track_record_length(X)
    @test length(n) == 5
    @test n[1] == minimum_track_record_length(x)
    @test n[3] == minimum_track_record_length(filter(!isnan, X[:, 3]))
    @test all(isnan, n[4:5])
    @test isnan(minimum_track_record_length(Float64[]))
    @test minimum_track_record_length(Float32.(y); alpha = 0.05f0) isa Float32
    @test_throws DomainError minimum_track_record_length(y; alpha = 0)
    @test_throws DomainError minimum_track_record_length(y; alpha = 0.5)
    @test_throws DomainError minimum_track_record_length(y; alpha = 0.7)
    @test_throws PO.IsNonFiniteError minimum_track_record_length(y; bsr = NaN)
    @test_throws PO.IsNonFiniteError minimum_track_record_length(y; rf = Inf)
end

@testset "deflated_sharpe_ratio" begin
    x, y, X, srs = sr_panel()
    pins = Dict(0.0 => [0.9999999999150345, 0.1488923431523469, 0.9999976642150865],
                0.0005 => [0.9992285680767888, 0.01037771783142452, 0.9702887559569111])
    for (r, v) in pins
        dsr = deflated_sharpe_ratio(X, srs; rf = r)
        @test isapprox(dsr[1:3], v; rtol = 1e-12)
        @test all(isnan, dsr[4:5])
        # It is the Probabilistic Sharpe Ratio against the expected maximum of the search.
        sr0 = expected_max_sharpe_ratio(length(srs), std(srs))
        @test isequal(dsr, probabilistic_sharpe_ratio(X; bsr = sr0, rf = r))
        @test dsr[2] == deflated_sharpe_ratio(y, srs; rf = r)
    end
    # One trial, or trials with no dispersion, leave the Probabilistic Sharpe Ratio.
    @test isapprox(deflated_sharpe_ratio(y, [0.3]), 0.7951196594394144; rtol = 1e-12)
    @test deflated_sharpe_ratio(y, [0.3]) == probabilistic_sharpe_ratio(y)
    @test deflated_sharpe_ratio(y, [0.3, 0.3]) == probabilistic_sharpe_ratio(y)
    # A `NaN` trial is dropped.
    @test deflated_sharpe_ratio(y, vcat(srs, NaN)) == deflated_sharpe_ratio(y, srs)
    # Fewer independent trials lower the benchmark and raise the ratio.
    @test deflated_sharpe_ratio(y, srs; n_trials = 10) > deflated_sharpe_ratio(y, srs)
    @test deflated_sharpe_ratio(y, srs; n_trials = 60) == deflated_sharpe_ratio(y, srs)
    @test deflated_sharpe_ratio(y, srs; n_trials = 1) == probabilistic_sharpe_ratio(y)
    @test deflated_sharpe_ratio(Float32.(y), Float32.(srs)) isa Float32
    @test_throws PortfolioOptimisers.IsEmptyError deflated_sharpe_ratio(y, Float64[])
    @test_throws PortfolioOptimisers.IsEmptyError deflated_sharpe_ratio(y, [NaN])
    @test_throws PortfolioOptimisers.IsNonFiniteError deflated_sharpe_ratio(y, [Inf])
    @test_throws PortfolioOptimisers.IsNonFiniteError deflated_sharpe_ratio(y,
                                                                            [0.05, 0.1,
                                                                             -Inf])
    @test_throws DomainError deflated_sharpe_ratio(y, srs; n_trials = 0.5)
end

@testset "deflated_sharpe_ratio: the winner of a search with no skill" begin
    rng = StableRNG(0)
    trials = 0.01 .* randn(rng, 1000, 40)
    srs = vec(mean(trials; dims = 1) ./ std(trials; dims = 1))
    winner = trials[:, argmax(srs)]
    dsr = deflated_sharpe_ratio(winner, srs)
    @test 0 <= dsr < 0.95
    # It looks significant when the search behind it is ignored.
    @test deflated_sharpe_ratio(winner, [maximum(srs)]) > dsr
end

@testset "implied_independent_trials" begin
    @test implied_independent_trials(10, 0.0) == 10
    @test implied_independent_trials(10, 1.0) == 1
    @test implied_independent_trials(10, 0.25) == 7.75
    @test implied_independent_trials(1, 0.3) == 1
    # The least mean correlation of a correlation matrix gives M + 1.
    @test isapprox(implied_independent_trials(5, -0.249), 5.996)
    # The matrix method reads the mean of the entries off the diagonal.
    C = [1.0 0.2 0.4; 0.2 1.0 0.6; 0.4 0.6 1.0]
    @test isapprox(implied_independent_trials(C), 0.4 + 0.6 * 3)
    @test implied_independent_trials(ones(1, 1)) == 1
    @test_throws DomainError implied_independent_trials(0, 0.1)
    @test_throws DomainError implied_independent_trials(10, 1.1)
    @test_throws DomainError implied_independent_trials(10, -0.2)
    # The source takes a positive definite matrix, so the bound itself is refused, even from
    # a singular correlation matrix that reaches it.
    @test_throws DomainError implied_independent_trials(2, -1.0)
    @test_throws DomainError implied_independent_trials([1.0 -1.0; -1.0 1.0])
    @test_throws DomainError implied_independent_trials(zeros(0, 0))
    @test_throws DimensionMismatch implied_independent_trials(ones(2, 3))
end

# Trials whose sample correlation matrix is `C` up to rounding: centred orthonormal columns
# times the Cholesky factor of `C`, scaled so that each trial has its own mean.
function trials_with_correlation(rng, T, C)
    M = size(C, 1)
    Z = randn(rng, T, M)
    Q = Matrix(qr(Z .- mean(Z; dims = 1)).Q)
    return 0.01 .* (Q * cholesky(Symmetric(C)).U) .+ 2e-5 .* randn(rng, 1, M)
end
# `K` groups of `b` trials, with a correlation of `r` in a group and `q` between groups.
function grouped_correlation(K, b, r, q)
    return [i == j ? 1.0 : (div(i - 1, b) == div(j - 1, b) ? r : q)
            for i in 1:(K * b), j in 1:(K * b)]
end

@testset "number_effective_trials: the counts of a correlation matrix" begin
    rng = StableRNG(2942)
    M = 100
    # The closed forms at a common correlation of `r`: the eigenvalues are `1 + (M - 1) r`
    # once and `1 - r` in the other places.
    r = 0.5
    R = trials_with_correlation(rng, 400, grouped_correlation(1, M, r, 0.0))
    @test number_effective_trials(AllTrials(), R) === M
    @test isapprox(number_effective_trials(MeanCorrelationTrials(), R), r + (1 - r) * M;
                   rtol = 1e-8)
    @test isapprox(number_effective_trials(NyholtTrials(), R), 1 + (M - 1) * (1 - r^2);
                   rtol = 1e-8)
    @test isapprox(number_effective_trials(LiJiTrials(), R), 1.5 + (M - 1) * (1 - r);
                   rtol = 1e-8)
    @test isapprox(number_effective_trials(GalweyTrials(), R),
                   (sqrt(1 + (M - 1) * r) + (M - 1) * sqrt(1 - r))^2 / M; rtol = 1e-8)
    # A long sample in `Float32` keeps the eigenvalues below one. The volatility is 0.001.
    T = 60_000
    X = trials_with_correlation(StableRNG(T), T, grouped_correlation(1, M, 0.9, 0.0))
    X = Float32.(0.1 * sqrt(T) .* X)
    @test isapprox(number_effective_trials(LiJiTrials(), X), 11; rtol = 1e-3)
    # The centred form does not see a common correlation.
    @test isapprox(number_effective_trials(CentredGalweyTrials(), R), M - 1; rtol = 1e-8)

    # Ten independent groups of ten trials.
    R = trials_with_correlation(rng, 400, grouped_correlation(10, 10, 0.9, 0.0))
    @test isapprox(number_effective_trials(MeanCorrelationTrials(), R), 91.9; atol = 0.05)
    @test isapprox(number_effective_trials(NyholtTrials(), R), 92.71; atol = 0.005)
    @test isapprox(number_effective_trials(LiJiTrials(), R), 20; atol = 1e-6)
    @test isapprox(number_effective_trials(GalweyTrials(), R), 34.37; atol = 0.005)
    @test isapprox(number_effective_trials(CentredGalweyTrials(), R), 34.02; atol = 0.005)

    # The variance form of the source and the form on the squared entries agree.
    L, _ = PortfolioOptimisers.trial_null_loadings(R)
    C = PortfolioOptimisers.trial_correlation(L)
    @test isapprox(C, cor(R); atol = 1e-12)
    @test isapprox(number_effective_trials(NyholtTrials(), R),
                   1 + (M - 1) * (1 - var(eigvals(Symmetric(C))) / M); rtol = 1e-8)
end

@testset "number_effective_trials: groups of equal trials, and the limits" begin
    R = 0.01 * [1 1 1; 1 -1 -1; -1 1 1; -1 -1 -1]
    # Two independent trials, one of them given two times. The eigenvalues are 0, 1 and 2, so
    # the count of Li and Ji reads each jump at an eigenvalue that rounding can move.
    @test number_effective_trials(AllTrials(), R) == 3
    @test isapprox(number_effective_trials(LiJiTrials(), R), 2; atol = 1e-10)
    @test isapprox(number_effective_trials(GalweyTrials(), R), (1 + sqrt(2))^2 / 3)
    @test isapprox(number_effective_trials(NyholtTrials(), R), 7 / 3)
    @test isapprox(number_effective_trials(MeanCorrelationTrials(), R), 7 / 3)
    x = randn(StableRNG(1), 300)
    one_count = (MeanCorrelationTrials(), NyholtTrials(), LiJiTrials(), GalweyTrials(),
                 CentredGalweyTrials(), MatchedMaximumTrials(; n_sim = 200))
    for est in one_count
        # One trial, and one trial given many times.
        @test isapprox(number_effective_trials(est, reshape(x, :, 1)), 1; atol = 1e-8)
        @test isapprox(number_effective_trials(est, repeat(x, 1, 40)), 1; atol = 1e-8)
        # One strategy at two leverages, and one strategy before and after a constant fee.
        @test isapprox(number_effective_trials(est, [x 2x]), 1; atol = 1e-8)
        @test isapprox(number_effective_trials(est, [x x .- 1e-4]), 1; atol = 1e-8)
    end
    # A number is its own count.
    @test number_effective_trials(7.5, R) === 7.5
    # Two trials with opposite returns reach the least mean correlation, on either side of it
    # in rounding. The closed form there is `M + 1`.
    rng = StableRNG(7)
    for _ in 1:50
        y = randn(rng, 60)
        @test isapprox(number_effective_trials(MeanCorrelationTrials(), [y -y]), 3)
    end
    # Rounding puts no count below one, which the benchmark refuses. One positive eigenvalue
    # is the case of equal trials for `GalweyTrials`, and of each pair for the centred form.
    for _ in 1:50
        X = randn(rng, 60, 2)
        @test number_effective_trials(GalweyTrials(), repeat(X[:, 1], 1, 6)) >= 1
        @test number_effective_trials(CentredGalweyTrials(), X) >= 1
        @test isapprox(deflated_sharpe_ratio(X[:, 1], X; n_trials = CentredGalweyTrials()),
                       probabilistic_sharpe_ratio(X[:, 1]))
    end
end

# The returns of the prices that the returns `r` give. Each one is a ratio less one, so its
# round-off has the size of the ratio and not of the return.
function returns_from_prices(r)
    p = cumprod(vcat(100 * one(eltype(r)), 1 .+ r))
    return p[2:end] ./ p[1:(end - 1)] .- 1
end

@testset "number_effective_trials: equal trials whose returns come from prices" begin
    ests(n) = (MeanCorrelationTrials(), NyholtTrials(), LiJiTrials(), GalweyTrials(),
               CentredGalweyTrials(), MatchedMaximumTrials(; n_sim = n, seed = 1))
    matched = last(ests(50))
    for (F, s) in ((Float64, 1e-3), (Float32, 1e-3), (Float32, 1e-4)), n in (36, 60, 250),
        g in 1:20

        r = F.(s .* randn(StableRNG(g), n))
        # One strategy, the same strategy after a fee, and the same strategy at two leverages.
        R = hcat(returns_from_prices(r), returns_from_prices(r .- F(1e-4)),
                 returns_from_prices(2 .* r), returns_from_prices(r ./ 2))
        for est in ests(50), X in (R[:, 1:2], R)
            @test isapprox(number_effective_trials(est, X), 1; atol = 100 * sqrt(eps(F)))
        end
        @test number_effective_trials(matched, R) === one(F)
        # The best of them meets a benchmark of zero.
        @test isapprox(deflated_sharpe_ratio(R[:, 1], R; n_trials = matched),
                       probabilistic_sharpe_ratio(R[:, 1]))
        # A trial with gaps is the same one when the other trials have the same gaps.
        X = R[:, 1:2]
        X[1:7:end, :] .= F(NaN)
        @test number_effective_trials(matched, X) === one(F)
        X[2, 2] = F(NaN)
        @test isapprox(number_effective_trials(matched, X), 2.4835167; atol = 1e-3)
    end

    # The excess of an index fund, in `Float32`. The round-off moves the correlation of the
    # trials by more than the noise of the eigenvalues, at the jumps of these two counts.
    for g in 1:20
        r = Float32.(6.3e-6 .* randn(StableRNG(g), 60))
        R = hcat(returns_from_prices(r), returns_from_prices(2 .* r),
                 returns_from_prices(r .- 1.0f-5), returns_from_prices(3 .* r))
        for est in (LiJiTrials(), CentredGalweyTrials())
            @test number_effective_trials(est, R) === 1.0f0
        end
    end

    r = 0.001 .* randn(StableRNG(1), 60)
    a = returns_from_prices(r)
    e = [isodd(t) ? 1.0 : -1.0 for t in 1:60]
    # A real difference of `1e-14` in each return, above the `2e-15` that the round-off can hide.
    b = returns_from_prices(r .- 1e-4) .+ 1e-14 .* e
    @test isapprox(number_effective_trials(matched, [a b]), 2.4835167; atol = 1e-6)
    @test number_effective_trials(matched, [a b];
                                  constant = ConstantBelowDistance(1e-13)) === 1.0
    # A small copy of one of them does not hide the difference. The reference is the trial with
    # the least round-off for its size.
    b = returns_from_prices(r .- 1e-4) .+ 2e-14 .* e
    @test number_effective_trials(matched, [a b returns_from_prices(r ./ 100)]) > 2
    # A rule that finds no series constant leaves the limit of the draws, which the
    # round-off of a price ratio exceeds.
    b = returns_from_prices(r .- 1e-4)
    none = ConstantBelowDistance(-1.0)
    @test isapprox(number_effective_trials(matched, [a b]; constant = none), 2.4835167;
                   atol = 1e-3)
    @test number_effective_trials(matched, [a a]; constant = none) === 1.0
    # Three trials on one line, `x`, `x + d` and `x - d`. The centred matrix has one positive
    # eigenvalue, of about `1e-20`, so the count is one. The difference is above the round-off of
    # the returns, and the eigenvalue is below the one of the correlations.
    x = 0.01 .* randn(StableRNG(3), 500)
    d = [isodd(t) ? 1e-12 : -1e-12 for t in 1:500]
    L, v = PortfolioOptimisers.trial_null_loadings([x x .+ d x .- d])
    @test !PortfolioOptimisers.trials_are_equal(L, v, PriceRatioRoundOff())
    @test number_effective_trials(CentredGalweyTrials(), [x x .+ d x .- d]) === 1.0
    # A trial whose spread is near its round-off does not make the others equal, in any order.
    # One return above the limit of the rule keeps it, where both of the others are high.
    c = returns_from_prices(0.001 .* randn(StableRNG(2), 60))
    d = fill(1e-4, 60)
    d[argmax(min.(a, c))] += 3.25 * eps()
    @test number_effective_trials(AllTrials(), [a c d]) == 3
    for X in ([a c d], [d a c], [c d a])
        @test number_effective_trials(matched, X) > 2
        @test number_effective_trials(CentredGalweyTrials(), X) > 1.5
    end
    # Two independent trials, each with two returns that are not zero. The bound that grows
    # with the count of the entries keeps each trial, and at the size of two price ratios it
    # is wider than the returns of both.
    X = zeros(Float32, 2500, 2)
    X[1:2, 1] .= (4.0f-4, -4.0f-4)
    X[3:4, 2] .= (4.0f-4, -4.0f-4)
    count = EntryCountRoundOff()
    @test number_effective_trials(AllTrials(), X; constant = count) == 2
    @test isapprox(number_effective_trials(matched, X; constant = count), 2.4835167;
                   atol = 1e-3)
    @test isapprox(number_effective_trials(LiJiTrials(), X; constant = count), 2;
                   atol = 1e-3)
    # One series given two times stays one trial there.
    @test number_effective_trials(matched, X[:, [1, 1]]; constant = count) === 1.0f0
    # Opposite trials, at a jump of the count of Li and Ji.
    for g in 1:200
        r = Float32.(0.001 .* randn(StableRNG(g), 1000))
        X = [returns_from_prices(r) returns_from_prices(-r)]
        @test isapprox(number_effective_trials(LiJiTrials(), X), 1; atol = 1e-3)
    end
end

@testset "MatchedMaximumTrials" begin
    rng = StableRNG(29)
    count(R; n = 20_000) = number_effective_trials(MatchedMaximumTrials(; n_sim = n,
                                                                        rng = StableRNG(5)),
                                                   R)
    # A common correlation leaves the count, which `MeanCorrelationTrials` cuts to 10.9.
    n0 = count(trials_with_correlation(rng, 400, Matrix(1.0I, 100, 100)))
    n9 = count(trials_with_correlation(rng, 400, grouped_correlation(1, 100, 0.9, 0.0)))
    @test isapprox(n0, 95; rtol = 0.03)
    @test isapprox(n9, 95; rtol = 0.03)
    # Groups lower it.
    ng = count(trials_with_correlation(rng, 400, grouped_correlation(10, 10, 0.9, 0.0)))
    @test isapprox(ng, 32.6; rtol = 0.03)
    # More trials than observations take the draws on the observations.
    @test 1 < count(randn(rng, 50, 100)) < 101
    # Two trials with a correlation below one have one value, whatever the draws are.
    X = randn(rng, 60, 2)
    @test isapprox(count(X; n = 1), 2.4835167; atol = 1e-6)
    @test isapprox(count(X; n = 7), 2.4835167; atol = 1e-6)

    # The count gives back the expected maximum in units of the dispersion.
    for q in (0.3, 1.0, 2.5, 5.0)
        @test isapprox(expected_max_sharpe_ratio(PortfolioOptimisers.matched_trials(q),
                                                 1.0), q; rtol = 1e-10)
    end
    # No count of the type reaches this ratio, so the upper bound is the answer.
    @test isapprox(PortfolioOptimisers.matched_trials(1e3), floatmax() / 4; rtol = 1e-10)

    # A seed repeats the count and does not move the generator of the caller.
    X = randn(rng, 80, 10)
    g = StableRNG(3)
    est = MatchedMaximumTrials(; n_sim = 100, rng = g, seed = 11)
    @test number_effective_trials(est, X) == number_effective_trials(est, X)
    @test g == StableRNG(3)
    est = MatchedMaximumTrials(; n_sim = 100, rng = g)
    @test number_effective_trials(est, X) != number_effective_trials(est, X)
    @test number_effective_trials(MatchedMaximumTrials(; n_sim = 100, seed = 1),
                                  Float32.(X)) isa Float32
    @test_throws DomainError MatchedMaximumTrials(; n_sim = 0)
    @test_throws DomainError PortfolioOptimisers.with_resource_limits(; max_n_sim = 10) do
        return MatchedMaximumTrials(; n_sim = 11)
    end
end

@testset "trial_null_loadings: gaps, short trials and trials with no Sharpe ratio" begin
    rng = StableRNG(8)
    X = randn(rng, 200, 5)
    X[1:150, 2] .= NaN     # a short trial
    X[1:2:end, 3] .= NaN   # a gap in every second observation
    X[:, 4] .= 0.03        # a constant trial
    X[3:end, 5] .= NaN     # two observations
    L, v = PortfolioOptimisers.trial_null_loadings(X)
    @test size(L) == (200, 3)
    @test !any(isnan, L)
    # The divisor of each column is the count of its returns times their standard deviation.
    @test isapprox(v,
                   [200 * std(X[:, 1]), 50 * std(X[151:200, 2]), 100 * std(X[2:2:200, 3])])
    @test all(iszero, L[1:150, 2])
    # The variance of a null Sharpe ratio is `(T - 1) / T^2`, so the short trial is wide.
    @test isapprox(vec(sum(abs2, L; dims = 1)), [199 / 200^2, 49 / 50^2, 99 / 100^2])
    # A pair shares the observations that both trials have.
    j = 151:200
    d1 = X[j, 1] .- mean(X[:, 1])
    d2 = X[j, 2] .- mean(X[j, 2])
    @test isapprox(sum(L[:, 1] .* L[:, 2]),
                   sum(d1 .* d2) / (200 * std(X[:, 1]) * 50 * std(X[j, 2])))
    # Pairwise correlations can be indefinite. This matrix cannot.
    @test minimum(eigvals(Symmetric(PortfolioOptimisers.trial_correlation(L)))) > -1e-12
    # The columns that count are those that have a Sharpe ratio.
    @test number_effective_trials(AllTrials(), X) == 3
    for est in (MeanCorrelationTrials(), NyholtTrials(), LiJiTrials(), GalweyTrials(),
                CentredGalweyTrials(), MatchedMaximumTrials(; n_sim = 50))
        @test 1 <= number_effective_trials(est, X) < 5
        @test_throws PortfolioOptimisers.IsEmptyError number_effective_trials(est,
                                                                              ones(5, 2))
        @test_throws PortfolioOptimisers.IsNonFiniteError number_effective_trials(est,
                                                                                  [1.0 Inf
                                                                                   2.0 3.0
                                                                                   4.0 1.0])
    end
end

@testset "deflated_sharpe_ratio on the returns of the trials" begin
    rng = StableRNG(42)
    R = trials_with_correlation(rng, 500, grouped_correlation(10, 10, 0.9, 0.0))
    srs = vec(mean(R; dims = 1) ./ std(R; dims = 1))
    x = R[:, argmax(srs)]
    # The raw count is the count of the method on the Sharpe ratios.
    @test isapprox(deflated_sharpe_ratio(x, R; n_trials = AllTrials()),
                   deflated_sharpe_ratio(x, srs); rtol = 1e-10)
    @test isapprox(deflated_sharpe_ratio(x, R; n_trials = 12.5),
                   deflated_sharpe_ratio(x, srs; n_trials = 12.5); rtol = 1e-10)
    # The default is the matched count, and it is below the raw count for these groups.
    n = number_effective_trials(MatchedMaximumTrials(; n_sim = 20_000, seed = 1), R)
    dsr = deflated_sharpe_ratio(x, R)
    @test isapprox(dsr, deflated_sharpe_ratio(x, srs; n_trials = n); rtol = 0.03)
    @test dsr > 1.05 * deflated_sharpe_ratio(x, R; n_trials = AllTrials())
    # The risk-free rate reaches the trials and the selected series.
    rf = 1e-5
    srf = vec((mean(R; dims = 1) .- rf) ./ std(R; dims = 1))
    @test isapprox(deflated_sharpe_ratio(x, R; rf = rf, n_trials = AllTrials()),
                   deflated_sharpe_ratio(x, srf; rf = rf); rtol = 1e-10)
    # A trial with no Sharpe ratio leaves the count and the dispersion.
    est = MatchedMaximumTrials(; n_sim = 100, seed = 1)
    @test isapprox(deflated_sharpe_ratio(x, hcat(R, fill(0.01, 500)); n_trials = est),
                   deflated_sharpe_ratio(x, R; n_trials = est); rtol = 1e-10)
    # A matrix of selected series meets one benchmark.
    @test isapprox(deflated_sharpe_ratio(R[:, 1:3], R; n_trials = est),
                   [deflated_sharpe_ratio(R[:, i], R; n_trials = est) for i in 1:3];
                   rtol = 1e-10)
    @test deflated_sharpe_ratio(Float32.(x), Float32.(R); n_trials = est) isa Float32
    @test_throws PortfolioOptimisers.IsNonFiniteError deflated_sharpe_ratio(x, R; rf = NaN)
    @test_throws PortfolioOptimisers.IsNonFiniteError deflated_sharpe_ratio(x,
                                                                            replace(R,
                                                                                    R[1] =>
                                                                                        Inf))
    @test_throws PortfolioOptimisers.IsEmptyError deflated_sharpe_ratio(x, ones(500, 2))
    @test_throws DomainError deflated_sharpe_ratio(x, R; n_trials = 0.5)
end

# The Sharpe ratios, the count and the dispersion read one set of trials. A count that keeps a
# cash trial divides its round-off by itself, and takes it as one more independent trial.
@testset "A trial that is constant to round-off" begin
    PO = PortfolioOptimisers
    rng = StableRNG(42)
    R = trials_with_correlation(rng, 500, grouped_correlation(10, 10, 0.9, 0.0))
    x = R[:, argmax(vec(mean(R; dims = 1) ./ std(R; dims = 1)))]
    cash = [isodd(t) ? 0.3 / 1000 : (0.1 + 0.2) / 1000 for t in 1:500]
    @test std(cash) > 0
    @test number_effective_trials(AllTrials(), hcat(R, cash)) === 100
    for est in
        (AllTrials(), MeanCorrelationTrials(), NyholtTrials(), LiJiTrials(), GalweyTrials(),
         CentredGalweyTrials(), MatchedMaximumTrials(; n_sim = 100, seed = 1))
        @test isapprox(number_effective_trials(est, hcat(R, cash)),
                       number_effective_trials(est, R); rtol = 1e-10)
        @test isapprox(deflated_sharpe_ratio(x, hcat(R, cash); n_trials = est),
                       deflated_sharpe_ratio(x, R; n_trials = est); rtol = 1e-10)
    end
    # A spread between the bounds of the two rules, about 7e-16 and 1.1e-13. The rule reaches
    # the Sharpe ratios and the count together.
    count = EntryCountRoundOff()
    fuzz = [0.0003 + (isodd(t) ? 1e-14 : -1e-14) for t in 1:500]
    F = hcat(R, fuzz)
    @test number_effective_trials(AllTrials(), F) === 101
    for est in
        (AllTrials(), MeanCorrelationTrials(), NyholtTrials(), LiJiTrials(), GalweyTrials(),
         CentredGalweyTrials(), MatchedMaximumTrials(; n_sim = 100, seed = 1), 12.5)
        @test isapprox(number_effective_trials(est, F; constant = count),
                       number_effective_trials(est, R); rtol = 1e-10)
        @test isapprox(deflated_sharpe_ratio(x, F; n_trials = est, constant = count),
                       deflated_sharpe_ratio(x, R; n_trials = est); rtol = 1e-10)
    end
    # The selected series meets the same rule.
    y = 0.0003 .+ 1e-14 .* randn(rng, 500)
    @test isnan(deflated_sharpe_ratio(y, F; n_trials = AllTrials(), constant = count))
    @test !isnan(deflated_sharpe_ratio(y, F; n_trials = AllTrials()))
    # A rule of the user reaches the count.
    @test number_effective_trials(AllTrials(), F;
                                  constant = ConstantBelowDistance(1e-13)) === 100
    # A trial has a column of loadings exactly when it has a Sharpe ratio.
    G = hcat(R[:, 1:6], cash, fuzz)
    G[1:3:end, 2] .= NaN
    G[1:450, 3] .= NaN
    G[3:end, 4] .= NaN
    G[1:3:end, 7] .= NaN
    G[1:100, 8] .= NaN
    for (r, n) in ((PriceRatioRoundOff(), 6), (count, 5))
        srs = [PO.sharpe_ratio_moments(g, 0; constant = r)[2] for g in eachcol(G)]
        @test Base.count(!isnan, srs) == n
        @test size(first(PO.trial_null_loadings(G; constant = r)), 2) == n
    end
    @test_throws PO.IsEmptyError number_effective_trials(AllTrials(), hcat(cash, cash))
end
