# The sweep of the drawdown and range scalars (#606): `AverageDrawdown`, `UlcerIndex`,
# `MaximumDrawdown` and their relative pairs, `WorstRealisation` and `Range`. One short path
# answers every measure against a hand computation, and the same path separates each absolute
# measure from its relative pair. The degenerate paths, the limits of the tail measures and the
# ordered-weights forms of the worst realisation and the range follow. Two defects: the weighted
# `average_drawdown` called `Statistics.mean(dd, w)`, which reads a plain weight vector as a
# function, and `owa_rg(1)` returned `[1]`, so the ordered-weights range of one observation was
# that observation and not zero.
using LinearAlgebra, Statistics, StatsBase

const PO = PortfolioOptimisers

# Every partial sum and every partial product of this path is exact in binary.
const _x606 = [0.125, -0.25, 0.0625, -0.125, 0.375]
const _d606 = [0.0, -0.25, -0.1875, -0.3125, 0.0]
const _rd606 = [0.0, -0.25, -0.203125, -0.302734375, -0.041259765625]
const _w606 = pweights([1.0, 1.0, 1.0, 1.0, 4.0])

@testset "Drawdown and range risk measures" begin
    @testset "One path, every measure against a hand computation" begin
        x = _x606
        @test PO.absolute_drawdown_vec(x) == _d606
        @test PO.relative_drawdown_vec(x) == _rd606
        @test AverageDrawdown()(x) == 0.15
        @test AverageDrawdown()(x) ≈ -mean(_d606)
        @test UlcerIndex()(x) ≈ sqrt(0.1953125 / 5)
        @test UlcerIndex()(x) ≈ sqrt(mean(abs2, _d606))
        @test MaximumDrawdown()(x) == 0.3125
        @test WorstRealisation()(x) == 0.25
        @test Range()(x) == 0.625
        @test RelativeAverageDrawdown()(x) == 0.159423828125
        @test RelativeAverageDrawdown()(x) ≈ -mean(_rd606)
        @test RelativeUlcerIndex()(x) ≈ sqrt(mean(abs2, _rd606))
        @test RelativeMaximumDrawdown()(x) == 0.302734375
    end
    @testset "Absolute against relative" begin
        x = _x606
        # The last return lifts the sum to a new peak, but not the compounded wealth.
        @test last(PO.absolute_drawdown_vec(x)) == 0
        @test last(PO.relative_drawdown_vec(x)) < 0
        @test RelativeAverageDrawdown()(x) > AverageDrawdown()(x)
        @test RelativeUlcerIndex()(x) > UlcerIndex()(x)
        # The deepest point is shallower when compounded: the fall from 1.125 is 30.27 %.
        @test RelativeMaximumDrawdown()(x) < MaximumDrawdown()(x)
        # One fall from the start is the same in both series.
        for (a, r) in ((AverageDrawdown(), RelativeAverageDrawdown()),
                       (UlcerIndex(), RelativeUlcerIndex()),
                       (MaximumDrawdown(), RelativeMaximumDrawdown()))
            @test a([-0.1]) ≈ 0.1
            @test r([-0.1]) ≈ 0.1
        end
        # The wealth stays positive when every return is above -1, so the relative
        # maximum drawdown stays below one, where the uncompounded one does not.
        @test RelativeMaximumDrawdown()([-0.9, -0.9]) ≈ 0.99
        @test MaximumDrawdown()([-0.9, -0.9]) ≈ 1.8
    end
    @testset "Observation weights" begin
        x = _x606
        @test AverageDrawdown(; w = _w606)(x) == 0.09375
        @test AverageDrawdown(; w = _w606)(x) ≈ -sum(_w606 .* _d606) / sum(_w606)
        @test UlcerIndex(; w = _w606)(x) == 0.15625
        @test RelativeAverageDrawdown(; w = _w606)(x) ≈ -sum(_w606 .* _rd606) / sum(_w606)
        @test RelativeUlcerIndex(; w = _w606)(x) ≈
              sqrt(sum(_w606 .* _rd606 .^ 2) / sum(_w606))
        # A zero weight drops the period from the mean, but its return still moves every
        # later drawdown.
        w0 = pweights([1.0, 0.0, 1.0, 1.0, 1.0])
        @test AverageDrawdown(; w = w0)(x) ≈ (0.1875 + 0.3125) / 4
        @test AverageDrawdown(; w = w0)(x) != AverageDrawdown()(x[[1, 3, 4, 5]])
        # The kernels take any weight vector: a plain one gave a MethodError in
        # `average_drawdown`.
        wv = collect(_w606)
        for dd in (_d606, _rd606)
            @test PO.average_drawdown(dd, wv) ≈ PO.average_drawdown(dd, _w606)
            @test PO.ulcer_index(dd, wv) ≈ PO.ulcer_index(dd, _w606)
            @test PO.average_drawdown(dd, ones(5)) ≈ PO.average_drawdown(dd, nothing)
            @test PO.ulcer_index(dd, ones(5)) ≈ PO.ulcer_index(dd, nothing)
        end
        # A root mean square is never below the mean of the same nonnegative values.
        for w in (nothing, _w606, w0)
            @test UlcerIndex(; w = w)(x) >= AverageDrawdown(; w = w)(x)
            @test RelativeUlcerIndex(; w = w)(x) >= RelativeAverageDrawdown(; w = w)(x)
        end
    end
    @testset "Degenerate paths" begin
        dd_rms = (AverageDrawdown(), RelativeAverageDrawdown(), UlcerIndex(),
                  RelativeUlcerIndex(), MaximumDrawdown(), RelativeMaximumDrawdown())
        # A path that never falls below its running peak has no drawdown.
        for x in ([0.01, 0.02, 0.0, 0.03], zeros(4), [0.1])
            for r in dd_rms
                @test iszero(r(x))
            end
        end
        @test WorstRealisation()([0.01, 0.02, 0.0, 0.03]) == 0
        @test WorstRealisation()([0.1, 0.2]) == -0.1
        @test iszero(WorstRealisation()(zeros(4)))
        @test Range()([0.01, 0.02, 0.0, 0.03]) == 0.03
        # One observation, or equal returns, has no range.
        @test Range()([-0.1]) == 0
        @test Range()([0.1]) == 0
        @test Range()(fill(0.02, 3)) == 0
        @test WorstRealisation()([-0.1]) == 0.1
    end
    @testset "The limits of the tail measures" begin
        x = _x606
        lo, hi = 1e-12, 1 - 1e-12
        @test ConditionalDrawdownatRisk(; alpha = hi)(x) ≈ AverageDrawdown()(x)
        @test ConditionalDrawdownatRisk(; alpha = lo)(x) ≈ MaximumDrawdown()(x)
        @test DrawdownatRisk(; alpha = lo)(x) ≈ MaximumDrawdown()(x)
        @test RelativeConditionalDrawdownatRisk(; alpha = hi)(x) ≈
              RelativeAverageDrawdown()(x)
        @test RelativeConditionalDrawdownatRisk(; alpha = lo)(x) ≈
              RelativeMaximumDrawdown()(x)
        @test ValueatRisk(; alpha = lo)(x) ≈ WorstRealisation()(x)
        @test ConditionalValueatRisk(; alpha = lo)(x) ≈ WorstRealisation()(x)
        @test ValueatRiskRange(; alpha = lo, beta = lo)(x) ≈ Range()(x)
        @test ConditionalValueatRiskRange(; alpha = lo, beta = lo)(x) ≈ Range()(x)
        # The maximum drawdown is the worst realisation of the drawdown series.
        @test WorstRealisation()(PO.absolute_drawdown_vec(x)) == MaximumDrawdown()(x)
        @test WorstRealisation()(PO.relative_drawdown_vec(x)) ==
              RelativeMaximumDrawdown()(x)
        @test Range()(x) ≈ WorstRealisation()(x) + maximum(x)
    end
    @testset "Range and WorstRealisation against their ordered weights" begin
        @test owa_rg(1) == [0.0]
        @test owa_rg(2) == [-1.0, 1.0]
        @test owa_rg(4) == [-1.0, 0.0, 0.0, 1.0]
        for x in (_x606, [-0.1], [0.3, -0.2], [0.05, 0.05, 0.05], 0.01 .* sin.(1:40))
            T = length(x)
            @test OrderedWeightsArray(; owa = owa_rg(T))(x) ≈ Range()(x) atol = 1e-15
            @test OWA_RG()(x) ≈ Range()(x) atol = 1e-15
            @test OrderedWeightsArray(; owa = owa_wr(T))(x) ≈ WorstRealisation()(x)
            @test OWA_WR()(x) ≈ WorstRealisation()(x)
        end
    end
end

# Issue #3281. After a return of +Inf the cumulative return and its peak are both infinite, and
# each later drawdown was NaN. The drawdown is the limit as the infinite returns grow together.
@testset "The drawdown series of an infinite return is its limit" begin
    dda, ddr = PO.absolute_drawdown_vec, PO.relative_drawdown_vec
    near(a, b) = isequal(a, b) || isapprox(a, b; atol = 1e-15)
    nears(a, b) = length(a) == length(b) && all(near.(a, b))
    x = [-0.02, 0.01, 0.03, 0.02, Inf, -0.1, 0.02]
    @test nears(dda(x), [-0.02, -0.01, 0, 0, 0, -0.1, -0.08])
    @test nears(ddr(x), [-0.02, -0.0102, 0, 0, 0, -0.1, -0.082])
    # The entries before the infinite return keep their bits.
    @test dda(x)[1:4] == dda(x[1:4]) && ddr(x)[1:4] == ddr(x[1:4])
    # Each row: the returns, the uncompounded series and the compounded series.
    for (y, a, r) in (([Inf, -Inf], [0, -Inf], [0, -Inf]),
                      # An equal number of gains ends an infinite loss of the sum, and the
                      # finite returns between them stay. A wealth below zero stays below zero.
                      ([-Inf, Inf], [-Inf, 0], [-Inf, -Inf]),
                      ([0.01, -Inf, -0.02, Inf, 0.01], [0, -Inf, -Inf, -0.02, -0.01],
                       [0, -Inf, -Inf, -Inf, -Inf]),
                      ([Inf, Inf, -0.1, -Inf, Inf], [0, 0, -0.1, -Inf, -0.1], [0, 0, -0.1, -Inf, -Inf]),
                      ([-Inf, -Inf, Inf], [-Inf, -Inf, -Inf], [-Inf, 0, 0]),
                      # A second factor below zero makes a wealth below zero a new peak.
                      ([-Inf, 0.1, -2, -0.1], fill(-Inf, 4), [-Inf, -Inf, 0, -0.1]),
                      ([Inf, -2, 0.1], [0, -2, -1.9], [0, -2, -2.1]),
                      # A wealth of zero stays at zero.
                      ([-1, Inf, 0.2], [-1, 0, 0], [-1, -1, -1]),
                      ([Inf, -1, -Inf], [0, -1, -Inf], [0, -1, -1]),
                      ([0.1, -Inf, 0.2], [0, -Inf, -Inf], [0, -Inf, -Inf]),
                      # A NaN return stays NaN.
                      ([NaN, Inf, 0.1], fill(NaN, 3), fill(NaN, 3)),
                      ([Inf, NaN, Inf], [0, NaN, NaN], [0, NaN, NaN]),
                      ([-Inf, NaN, Inf], [-Inf, NaN, NaN], [-Inf, NaN, NaN]))
        @test nears(dda(y), a)
        @test nears(ddr(y), r)
    end
    # Every series of four returns against the same series with the infinite returns at a large
    # size. At the size `M`, the relative series is at a distance of the order `1 / M`.
    setprecision(BigFloat, 512) do
        for y in Iterators.product(ntuple(_ -> (-Inf, Inf, -1.0, -2.5, -0.1, 0.3), 4)...)
            for f in (dda, ddr), M in (big(10.0)^30, big(10.0)^50)
                ref = f([isinf(v) ? M * sign(v) : big(v) for v in y])
                @test all(isinf(d) ? e < -1e9 : isapprox(d, e; atol = 1e-13)
                          for (d, e) in zip(f(collect(y)), ref))
            end
        end
    end
    @test dda(Float32[1, Inf, -1]) == Float32[0, 0, -1]
    @test eltype(dda(Float32[1, Inf, -1])) == eltype(ddr(Float32[1, Inf, -1])) == Float32
    # The arrays have the series of each slice, and a finite slice keeps its bits.
    X = [0.01 Inf -0.03; Inf -0.1 0.02; -0.2 -Inf 0.01; 0.1 0.2 -0.05]
    for (c, f) in ((false, dda), (true, ddr))
        D = drawdowns(X, c)
        @test all(nears(D[:, j], f(X[:, j])) for j in axes(X, 2))
        @test D[:, 3] == drawdowns(X[:, 3], c)
        R = drawdowns(X, c; dims = 2)
        @test all(nears(R[i, :], f(X[i, :])) for i in axes(X, 1))
        @test nears(drawdowns(x, c), f(x))
        @test nears(drawdowns(view(X, 1:2, 2), c), [0, -0.1])
        # A dimension that the array does not have gives one series for each entry.
        @test drawdowns([0.1, Inf, 0.2], c; dims = 2) == zeros(3)
        @test isempty(drawdowns(zeros(0, 2), c))
        Xn = copy(X)
        Xn[2, 3] = NaN
        @test isequal(isnan.(drawdowns(Xn, c)[:, 3]), [false, true, true, true])
    end
    # In a cumulative series the first infinite entry is a new peak. The series does not hold
    # the returns after it.
    y = [0.01, -0.02, Inf, -0.1, 0.02]
    for c in (false, true)
        cum(v) = drawdowns(v, c; cumulative = true)
        cy = cumulative_returns(y, c)
        cy0 = copy(cy)
        @test nears(cum(cy), [0, -0.02, 0, NaN, NaN])
        @test isequal(cy, cy0)
        @test cum(cy)[1:2] == cum(cy[1:2])
        @test isequal(cum([Inf, Inf]), [0, NaN])
        @test isequal(cum([1.5, Inf, 2.0, -Inf]), [0, 0, NaN, NaN])
        @test isequal(cum([1.5, NaN, Inf, 2.0]), [0, NaN, NaN, NaN])
        @test isequal(cum([1.5, Inf, NaN]), [0, 0, NaN])
        @test isequal(cum([1.5, -Inf, Inf, Inf]), [0, -Inf, 0, NaN])
        @test isequal(cum(Float32[2, Inf, Inf]), Float32[0, 0, NaN])
        # Each slice of an array of any number of dimensions, and a finite slice keeps its bits.
        C = [1.5 1.1 Inf; Inf 1.3 NaN; Inf 1.2 1.0; 2.0 1.25 1.4]
        D = cum(C)
        @test isequal(D, hcat([0, 0, NaN, NaN], cum(C[:, 2]), [0, NaN, NaN, NaN]))
        @test isequal(drawdowns(permutedims(C), c; cumulative = true, dims = 2),
                      permutedims(D))
        C3 = cat(C, [1.5 1.1 1.0; 1.4 1.3 0.9; 1.6 1.2 1.0; 2.0 Inf 1.4]; dims = 3)
        D3 = cum(C3)
        @test isequal(D3[:, :, 1], D) && isequal(D3[:, :, 2], cum(C3[:, :, 2]))
        @test isequal(D3[:, 2, 2], [cum([1.1, 1.3, 1.2]); 0])
        R3 = drawdowns(C3 .- 1, c; dims = 1)
        @test all(nears(R3[:, j, k], drawdowns(C3[:, j, k] .- 1, c)) for j in 1:3, k in 1:2)
        @test isequal(drawdowns(permutedims(C3, (3, 2, 1)), c; cumulative = true, dims = 3),
                      permutedims(D3, (3, 2, 1)))
    end
    # The measures read the series.
    for (r, v) in ((MaximumDrawdown(), 0.1), (RelativeMaximumDrawdown(), 0.1),
                   (AverageDrawdown(), 0.21 / 7), (RelativeAverageDrawdown(), 0.2122 / 7),
                   (UlcerIndex(), sqrt(0.0169 / 7)), (DrawdownatRisk(), 0.1),
                   (RelativeDrawdownatRisk(), 0.1), (ConditionalDrawdownatRisk(), 0.1),
                   (RelativeConditionalDrawdownatRisk(), 0.1), (EntropicDrawdownatRisk(), 0.1),
                   (RelativeEntropicDrawdownatRisk(), 0.1), (RelativisticDrawdownatRisk(), 0.1),
                   (RelativeRelativisticDrawdownatRisk(), 0.1), (PowerNormDrawdownatRisk(), 0.1),
                   (RelativePowerNormDrawdownatRisk(), 0.1))
        @test isapprox(r(x), v; atol = 1e-12)
        @test r([0.01, Inf, -Inf, 0.02]) == Inf
    end
    for r in
        (MaximumDrawdown(), RelativeMaximumDrawdown(), AverageDrawdown(), UlcerIndex())
        @test isnan(r([0.01, Inf, NaN, 0.02]))
    end
    # An observation of zero weight has no term, also at an infinite drawdown.
    w = pweights([1.0, 2, 1, 0, 0])
    for (A, U) in
        ((AverageDrawdown, UlcerIndex), (RelativeAverageDrawdown, RelativeUlcerIndex))
        @test isapprox(A(; w = w)([0.01, -0.02, 0.05, -Inf, 0.1]), 0.01; atol = 1e-15)
        @test isapprox(U(; w = w)([0.01, -0.02, 0.05, -Inf, 0.1]), sqrt(0.0002);
                       atol = 1e-15)
        @test A(; w = w)([0.01, -Inf, 0.05, 0.1, 0.1]) ==
              U(; w = w)([0.01, -Inf, 0.05, 0.1, 0.1]) ==
              Inf
        @test isnan(A(; w = w)([0.01, NaN, 0.05, 0.1, 0.1]))
        @test isnan(U(; w = w)([0.01, NaN, 0.05, 0.1, 0.1]))
    end
end
