#=
The rounding of a bin count, against exact arithmetic (#3053).

The bin count before the rounding comes from a closed form in floating point, and it can be one
rounding below or above a whole number. `RoundDown` then gave one bin too few, and `RoundUp` one
too many. `HacineGharbiRavier` had the defect at each such whole root of its two equations, and
`FreedmanDiaconis` at a number of rows that is a cube. Each nearest mode, the default
`RoundNearestTiesUp` among them, sent some exact halves to the wrong integer in the same way. The
references below solve each equation in `Rational{BigInt}`.

The default mode keeps the count of the closed form at each root that is not an exact half.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs

const PO = PortfolioOptimisers

const HBC_MODES = (RoundDown, RoundToZero, RoundUp, RoundFromZero, RoundNearest,
                   RoundNearestTiesUp, RoundNearestTiesAway)
# The least integer whose half is at least the root gives the root rounded by each mode. `above`
# takes a number of halves and answers in exact arithmetic with the sign of `h / 2 - root`.
function exact_count(above, r)
    c = findfirst(m -> above(2 * m) > 0, 1:(10 ^ 5)) - 1
    whole, half = iszero(above(2 * c)), above(2 * c + 1)
    if r in (RoundDown, RoundToZero)
        return c
    elseif r in (RoundUp, RoundFromZero)
        return whole ? c : c + 1
    end
    up = r == RoundNearest ? isodd(c) : true
    return half < 0 || (iszero(half) && up) ? c + 1 : c
end
# The equation of a pair of equal columns, `M^2 (M - 1) = 3 T`.
equal_root(T) = h -> sign(big(h)^2 * (h - 2) - 24 * Rational{BigInt}(T))
# The equation of two columns, `M^2 (M^2 - 1) (1 - rho^2) = 6 T`.
function pair_root(T, rho)
    # The rule reads the correlation through `1 - rho^2` alone, and rounds that number.
    q = Rational{BigInt}(1 - rho^2)
    return h -> sign(big(h)^2 * (big(h)^2 - 4) * q - 96 * Rational{BigInt}(T))
end
# `n` rows, `n` odd, with a range of `R` and an interquartile range of `q`.
function quartile_data(R, q, n)
    m = div(n - 3, 2)
    a = (R - q) / 2
    return [0.0; fill(a, m); a + q / 2; fill(a + q, m); R]
end

@testset "The rounding of a bin count" begin
    x = randn(StableRNG(3053), 40)
    hgr(r) = HacineGharbiRavier(; rounding = r)
    equal_bins(T, r) = PO.calc_num_bins(hgr(r), x, x, 1, 1, T)

    @testset "HacineGharbiRavier, a pair of equal columns" begin
        # The counts that were wrong, by one bin.
        for (T, k) in
            ((60, 6), (98, 7), (1836, 18), (3388, 22), (4416, 24), (5000, 25), (70800, 60))
            @test equal_bins(T, RoundDown) === equal_bins(T, RoundToZero) === k
            @test equal_bins(T, RoundUp) === k
            @test equal_bins(T - 1, RoundDown) === k - 1
            @test equal_bins(T + 1, RoundDown) === k
        end
        for (T, k) in ((300, 10), (24108, 42), (25886, 43), (29700, 45), (36096, 48))
            @test equal_bins(T, RoundUp) === equal_bins(T, RoundFromZero) === k
            @test equal_bins(T, RoundDown) === k
            @test equal_bins(T - 1, RoundUp) === k
            @test equal_bins(T + 1, RoundUp) === k + 1
        end
        # Each whole root to 200 bins with its two neighbours, and each small number of rows.
        whole = [div(m^2 * (m - 1), 3) for m in 3:200 if iszero(mod(m^2 * (m - 1), 3))]
        for r in HBC_MODES
            @test all(T -> equal_bins(T, r) == exact_count(equal_root(T), r),
                      [1:400; whole; whole .- 1; whole .+ 1])
            # The count of frequency weights has the integer type of their sum.
            @test all(T -> equal_bins(T, r) == exact_count(equal_root(T), r),
                      UInt64.(whole))
        end
        # A root of 1.5 million bins: the test of the root leaves `Int64`.
        m = 1_500_000
        T = div(m^2 * (m - 1), 3)
        @test equal_bins(T, RoundDown) === equal_bins(T, RoundUp) === m
        @test equal_bins(T - 1, RoundDown) === m - 1
        @test equal_bins(T + 1, RoundUp) === m + 1
    end

    @testset "HacineGharbiRavier, a Kish count" begin
        # A count that is not whole has no whole root, however near it is.
        for T in (60.0, 98.0, 300.0, 5000.0, 24108.0), r in HBC_MODES
            for Te in (T, prevfloat(T), nextfloat(T), T - 0.3, T + 0.3, big(T))
                @test equal_bins(Te, r) == exact_count(equal_root(Te), r)
            end
        end
        @test equal_bins(prevfloat(60.0), RoundDown) == 5
        @test equal_bins(nextfloat(300.0), RoundUp) == 11
        # An exact half needs a count that is not whole. The root is `k + 1/2`, and the closed
        # form of the default was below it at each count but 180.625.
        for (T, k) in
            ((121.875, 7), (180.625, 8), (2731.625, 20), (4141.875, 23), (10087.875, 31))
            @test iszero(equal_root(T)(2 * k + 1))
            @test equal_bins(T, RoundNearestTiesUp) === k + 1
            @test equal_bins(T, RoundNearestTiesAway) === k + 1
            @test equal_bins(T, RoundNearest) === k + isodd(k)
            @test equal_bins(prevfloat(T), RoundNearestTiesUp) === k
            @test equal_bins(nextfloat(T), RoundNearest) === k + 1
        end
        # Weights that are worth 60 rows, through the estimate that reads the count.
        X = randn(StableRNG(3053), 60, 2)
        w = aweights(ones(60))
        @test PO.observation_weight_count(w, 60) == 60
        for r in HBC_MODES
            weighted = PO.mutual_info(X, hgr(r), true, nothing, w)
            @test weighted ≈ PO.mutual_info(X, hgr(r)) rtol = 1e-10
        end
        @test PO.mutual_info(X[:, 1:1], hgr(RoundDown), false) ≈
              PO.mutual_info(X[:, 1:1], 6, false) rtol = 1e-10
    end

    @testset "HacineGharbiRavier, two columns" begin
        # Two columns of signs with a correlation of exactly zero, and two of exactly one half.
        a, b = repeat([1.0, 1.0, -1.0, -1.0], 3), repeat([1.0, -1.0], 6)
        c = repeat([1.0, -1.0]; inner = 8)
        d = copy(c)
        d[[1, 2, 9, 10]] .*= -1
        @test iszero(cor(a, b))
        @test cor(c, d) == 0.5
        for (T, k) in ((12, 3), (210, 6), (392, 7), (2420, 11), (13872, 17))
            @test PO.calc_num_bins(hgr(RoundDown), a, b, 1, 2, T) === k
            @test PO.calc_num_bins(hgr(RoundUp), a, b, 1, 2, T) === k
            @test PO.calc_num_bins(hgr(RoundDown), a, b, 1, 2, T - 1) === k - 1
            @test PO.calc_num_bins(hgr(RoundUp), a, b, 1, 2, T + 1) === k + 1
        end
        # The closed form in `Float32` was too large at these counts, and `RoundUp` read it.
        for (T, k) in ((392, 7), (1080, 9), (4732, 13), (6370, 14))
            @test PO.calc_num_bins(hgr(RoundUp), Float32.(a), Float32.(b), 1, 2, T) === k
        end
        for (T, k) in ((9, 3), (294, 7), (1815, 11), (3549, 13))
            @test PO.calc_num_bins(hgr(RoundDown), c, d, 1, 2, T) === k
            @test PO.calc_num_bins(hgr(RoundUp), c, d, 1, 2, T) === k
        end
        y = randn(StableRNG(3054), 40)
        for (u, v) in ((a, b), (c, d), (x, y)), r in HBC_MODES
            rho = cor(u, v)
            @test all(T -> PO.calc_num_bins(hgr(r), u, v, 1, 2, T) ==
                           exact_count(pair_root(T, rho), r), 1:400)
        end
        # Roots that are an exact half, at a Kish count: 3.5, 6.5 and 8.5.
        for (T, k) in ((22.96875, 3), (290.46875, 6), (857.96875, 8))
            @test iszero(pair_root(T, 0.0)(2 * k + 1))
            @test PO.calc_num_bins(hgr(RoundNearestTiesUp), a, b, 1, 2, T) === k + 1
            @test PO.calc_num_bins(hgr(RoundNearest), a, b, 1, 2, T) === k + isodd(k)
        end
        # Two columns that are almost equal. The factor `1 - rho^2` is about 1e-12, and a test
        # of the root that subtracts `rho^2` later would lose the count.
        for s in 1:200, r in HBC_MODES
            z = x .+ 1e-6 .* randn(StableRNG(s), 40)
            rho = cor(x, z)
            0 < 1 - rho^2 < 1e-10 || continue
            m = sqrt(1 + sqrt(1 + 24 * 40 / big(1 - rho^2))) / sqrt(big(2))
            @test PO.calc_num_bins(hgr(r), x, z, 1, 2, 40) == PO.round_count(m, r)
        end
    end

    @testset "FreedmanDiaconis" begin
        fd(z, r) = PO.calc_num_bins(FreedmanDiaconis(; rounding = r), z, z, 1, 1)
        # The range, the interquartile range, the number of rows, and the whole quotient.
        for (R, q, n, k) in
            ((35.0, 3.5, 27, 15), (33.0, 5.5, 125, 15), (55.0, 5.5, 125, 25),
             (21.0, 3.5, 125, 15), (42.0, 7.0, 125, 15), (17.0, 4.25, 343, 14),
             (17.0, 8.5, 343, 7))
            z = quartile_data(R, q, n)
            @test (length(z), maximum(z) - minimum(z),
                   PO.interquartile_range(z, nothing)) == (n, R, q)
            for r in HBC_MODES
                @test fd(z, r) === k
            end
            # Equal weights are worth each row, and the pair reads the larger count.
            wz = aweights(ones(n))
            @test PO.interquartile_range(z, wz) == q
            for r in (RoundDown, RoundUp)
                @test PO.calc_num_bins(FreedmanDiaconis(; rounding = r), z, fill(1.0, n), 1,
                                       2, n, wz) === k
                @test PO.calc_num_bins(FreedmanDiaconis(; rounding = r), fill(1.0, n), z, 1,
                                       2) === k
            end
        end
        # A quotient of the exact half `k + 1/2`.
        for (R, q, n, k) in
            ((35.0, 7.0, 27, 7), (33.0, 11.0, 125, 7), (55.0, 11.0, 125, 12),
             (9.0, 9.0, 343, 3), (15.0, 15.0, 2197, 6))
            z = quartile_data(R, q, n)
            @test fd(z, RoundNearestTiesUp) === fd(z, RoundNearestTiesAway) === k + 1
            @test fd(z, RoundNearest) === k + isodd(k)
            @test fd(z, RoundUp) === fd(z, RoundDown) + 1
        end
        # A quotient that is not whole, and the five bins of a zero interquartile range.
        kx = (maximum(x) - minimum(x)) / PO.bin_width(FreedmanDiaconis(), x)
        s = [zeros(35); 1.0:5.0]
        for r in HBC_MODES
            @test fd(x, r) === PO.round_count(kx, r)
            @test fd(s, r) === 5
            @test fd(fill(0.1, 40), r) === 1
        end
    end

    @testset "the default mode keeps the count of a root that is not a half" begin
        # A whole number of rows has no root that is an exact half.
        for T in 1:2000
            z = cbrt(8 + 324 * T + 12 * sqrt(36 * T + 729 * T^2))
            @test equal_bins(T, RoundNearestTiesUp) ===
                  PO.round_count(z / 6 + 2 / (3 * z) + 1 / 3, RoundNearestTiesUp)
        end
    end
end
