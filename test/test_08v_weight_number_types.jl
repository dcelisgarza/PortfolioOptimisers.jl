#=
The number type of the observation weights, and of a number that the library rounds.

  - Integer weights whose sum squares above `typemax(Int)` gave a wrapped count and a wrapped
    dependence, with no message (#3044).
  - Weights that store a range raised a `MethodError` where a mask cut them (#3047).
  - `BigFloat` has no `round` for the modes that send a half up, so an exponentially weighted
    estimator with a `BigFloat` decay did not construct (#3041).

Each reference value comes from exact arithmetic, `Rational{BigInt}` or `BigFloat`.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra

const PO = PortfolioOptimisers

const WNT_KINDS = (aweights, fweights, pweights)
function wnt_returns()
    X = randn(StableRNG(3044), 60, 3) * [1.0 0.5 0.2; 0.0 1.0 0.4; 0.0 0.0 1.0] ./ 100
    # A tie in one column, and a tie in two columns at the same rows.
    X[7, 2] = X[9, 2]
    X[11, 1] = X[13, 1]
    X[11, 3] = X[13, 3]
    return X
end
# Weights of the scale of a count, and large weights of each machine type that are a multiple
# of them. The square of the sum leaves `Int64` for each large vector.
wnt_base() = rand(StableRNG(3047), 1:20, 60)
wnt_large(b) = (Int32.(b .* 10^8), b .* 10^8, b .* 10^12)
exact_kish(w) = sum(big, w)^2 // sum(abs2 ∘ big, w)
function exact_kendall(x, y, w)
    v = big.(w)
    S = nx = ny = big(0)
    for t in eachindex(x), u in 1:(t - 1)
        p = v[t] * v[u]
        a, b = sign(x[t] - x[u]), sign(y[t] - y[u])
        S += p * Int(a * b)
        nx += p * !iszero(a)
        ny += p * !iszero(b)
    end
    return Float64(S / sqrt(BigFloat(nx) * ny))
end
function exact_dcov2(A, B, w)
    v = big.(w)
    M = big.(A) .* big.(B)
    return Float64(dot(v, M * v) / sum(v)^2)
end
function mutual_info_of(bins, w, X)
    return cor(PO.factory(MutualInformationCovariance(; bins = bins), w), X)
end

@testset "The number type of the observation weights" begin
    X = wnt_returns()
    T = size(X, 1)
    b = wnt_base()

    @testset "the type of a product of two sums" begin
        @test PO.widen_if_integer(Int32) === PO.widen_if_integer(Int64) === Int128
        @test PO.widen_if_integer(BigInt) === BigInt
        @test PO.widen_if_integer(Float32) === Float32
        @test PO.widen_if_integer(Rational{Int}) === Rational{Int}
        @test PO.widen_if_integer(3) === Int128(3)
        @test PO.widen_if_integer(0.5) === 0.5
        x = [0.5, 1.5]
        @test PO.widen_if_integer(x) === x
        @test PO.widen_if_integer(Int32[1, 2]) isa Vector{Int128}
        @test PO.weight_product_root(0.5, 0.5) === 0.5
        @test PO.weight_product_root(3, 12) === 6.0
        @test PO.weight_product_root(Int128(10)^20, Int128(10)^20) ≈ 1e20
    end

    @testset "the Kish count of large integer weights" begin
        for v in wnt_large(b), kind in WNT_KINDS
            w = kind(v)
            n = Float64(exact_kish(v))
            @test sum(w) isa Int64
            @test PO.weight_observation_count(KishObservationCount(), w) ≈ n
            if kind !== fweights
                @test PO.observation_weight_count(w, T) ≈ n
                @test sum(PO.kish_frequency_weights(w)) ≈ n
                @test PO.simple_variance_count(w, false, trues(T)).n ≈ n
            end
        end
        # Weights of the scale of a count, and weights in floating point, keep their bits, and
        # exact weights stay exact.
        old(w) = sum(w)^2 / sum(abs2, w)
        for w in (aweights(b), aweights(b / 7), aweights(Float32.(b)), b, b / 7)
            @test PO.weight_observation_count(KishObservationCount(), w) === old(w)
        end
        @test PO.weight_observation_count(KishObservationCount(), b .// 7) === old(b .// 7)
    end

    @testset "the divisor of large integer weights" begin
        for v in wnt_large(b), kind in WNT_KINDS
            w, wf = kind(v), kind(Float64.(v))
            c, cf = PO.simple_variance_count(w, true, trues(T)),
                    PO.simple_variance_count(wf, true, trues(T))
            @test c.n ≈ cf.n
            @test c.m ≈ cf.m
            @test var(SimpleVariance(; w = w), X) ≈ var(SimpleVariance(; w = wf), X)
        end
        # `StatsBase` forms the product of the sum and a count in the type of the sum.
        v = fill(4 * 10^15, 60)
        w = pweights(v)
        @test PO.weighted_moment_correction(w, true) ≈ Float64(60 // (sum(big, v) * 59))
        @test var(SimpleVariance(; w = w), X) ≈ var(SimpleVariance(), X)
        @test PO.weighted_moment_correction(w, false) === StatsBase.varcorrection(w, false)
        for v in (b, b / 7)
            @test PO.weighted_moment_correction(pweights(v), true) ===
                  StatsBase.varcorrection(pweights(v), true)
        end
    end

    @testset "the dependence statistics of large integer weights" begin
        for v in wnt_large(b), kind in WNT_KINDS
            w = kind(v)
            tau = cor(PO.factory(KendallCovariance(), w), X)
            @test all(isone, diag(tau))
            for j in 1:3, i in 1:3
                @test tau[i, j] ≈ exact_kendall(X[:, i], X[:, j], v)
            end
            A = PO.calc_centred_dists(abs.(X[:, 1] .- X[:, 1]'), aweights(Float64.(v)))
            B = PO.calc_centred_dists(abs.(X[:, 2] .- X[:, 2]'), aweights(Float64.(v)))
            @test PO.calc_dcov2(A, B, w) ≈ exact_dcov2(A, B, v)
            # The reference holds the same weights in `Float64`. The divisor of frequency weights
            # reads their scale, so weights of another scale can move a threshold.
            wf = kind(Float64.(v))
            for ce in (DistanceCovariance(), SpearmanCovariance(), GerberCovariance(),
                       GerberCovariance(; alg = Gerber1()), GerberCovariance(; alg = Gerber2()),
                       GerberIQCovariance(), SmythBrobyCovariance(),
                       SmythBrobyCovariance(; alg = SmythBrobyGerber1()),
                       SmythBrobyCovariance(; alg = SmythBrobyCount1()),
                       LowerTailDependenceCovariance(; alpha = 0.2))
                @test cor(PO.factory(ce, w), X) ≈ cor(PO.factory(ce, wf), X)
            end
        end
        # The statistic of weights of the scale of a count keeps its bits in each type.
        k = PO.kendall_tau(X, Float64.(b))
        @test PO.kendall_tau(X, b) == PO.kendall_tau(X, Int32.(b)) == k
    end

    @testset "the histogram of large frequency weights" begin
        # The rule of `HacineGharbiRavier` reads the sum as a count, so a large sum asks for a
        # histogram of more bins than the memory holds. A fixed number of bins reads the
        # weights in the histogram alone.
        for v in wnt_large(b), kind in WNT_KINDS
            @test mutual_info_of(6, kind(v), X) ≈ mutual_info_of(6, kind(Float64.(v)), X)
        end
        x = X[:, 1]
        for v in wnt_large(b)
            w = fweights(v)
            n = big(sum(w))
            z = cbrt(8 + 324 * n + 12 * sqrt(BigFloat(36 * n + 729 * n^2)))
            @test PO.calc_num_bins(HacineGharbiRavier(), x, x, 1, 1, sum(w), w) ==
                  round(Int, z / 6 + 2 / (3 * z) + big(1) / 3)
        end
        H = [40 3 1; 2 50 7; 0 5 60]
        @test PO.intrinsic_mutual_info(H * 10^9) ≈ PO.intrinsic_mutual_info(H)
        @test PO.intrinsic_mutual_info(H) ≈ PO.intrinsic_mutual_info(Float64.(H))
    end

    @testset "weights that store a range" begin
        f = trues(T)
        f[5:9] .= false
        Xg = copy(X)
        Xg[5:9, 2] .= NaN
        for kind in WNT_KINDS
            r, v = kind(1:T), kind(collect(1:T))
            for corrected in (true, false), m in (f, trues(T))
                c, cv = PO.simple_variance_count(r, corrected, m),
                        PO.simple_variance_count(v, corrected, m)
                @test c.n == cv.n
                @test c.m == cv.m
            end
            for bins in (HacineGharbiRavier(), 6)
                @test mutual_info_of(bins, r, X) == mutual_info_of(bins, v, X)
                @test isequal(PO.mutual_info(Xg, bins, true, PO.gapped_columns(Xg), r),
                              PO.mutual_info(Xg, bins, true, PO.gapped_columns(Xg), v))
            end
            for ce in (KendallCovariance(), SpearmanCovariance(), DistanceCovariance(),
                       GerberCovariance(), LowerTailDependenceCovariance(; alpha = 0.2))
                @test cor(PO.factory(ce, r), X) == cor(PO.factory(ce, v), X)
            end
        end
        # The views of an entropy pooling fit cut the prior probabilities at their support.
        pr = prior(EmpiricalPrior(), X)
        r, v = pweights(0:(T - 1)), pweights(collect(0:(T - 1)))
        @test PO.ep_view_prior(nothing, pr, r).X ≈ PO.ep_view_prior(nothing, pr, v).X
        # The count of frequency weights is their sum, so the cut keeps the kind.
        @test PO.simple_variance_count(fweights(1:T), false, f).n == sum((1:T)[f])
    end
end

@testset "A number of each type rounds to a count" begin
    modes = (RoundNearestTiesUp, RoundNearestTiesAway, RoundNearest, RoundDown, RoundUp,
             RoundToZero, RoundFromZero)
    for x in
        (0.0, 0.49999999999999994, 0.5, 1.0, 2.5, 3.5, 6.499999999999999, 41.7, 2.0^53),
        r in modes

        c = round(Int, x, r)
        @test PO.round_count(x, r) === c
        @test PO.round_count(big(x), r) === c
        @test PO.round_count(rationalize(BigInt, x; tol = 0), r) === c
    end
    @test PO.round_count(2.5f0, RoundNearestTiesUp) === 3
    @test PO.round_count(7, RoundNearestTiesUp) === 7
    @test_throws InexactError PO.round_count(Inf, RoundNearestTiesUp)

    @testset "a `BigFloat` decay gives the default counts" begin
        d, db = 0.9, big"0.9"
        for E in (ExpWeightedExpectedReturns, ExpWeightedVariance, ExpWeightedCovariance)
            @test E(; decay = db).min_obs === E(; decay = d).min_obs === 7
            @test E(; decay = db, rounding = RoundDown).min_obs === 6
        end
        for E in (RegimeAdjustedExpWeightedVariance, RegimeAdjustedExpWeightedCovariance)
            e, eb = E(; decay = d), E(; decay = db)
            @test eb.min_obs === e.min_obs === 7
            @test eb.regime_min_obs === e.regime_min_obs === 3
        end
        # The slower of the two decays sets the warm-up.
        @test RegimeAdjustedExpWeightedCovariance(; decay = d, cor_decay = big"0.95").min_obs ===
              14
    end

    @testset "a separation budget at a `BigFloat` quantile" begin
        # The median of the hops 2 and 3 is an exact half.
        hops, m = reshape([2, 3], 2, 1), [true]
        for r in (RoundNearestTiesUp, RoundNearestTiesAway, RoundDown)
            at(q) = PO.resolve_separation(HopCount(; n = FractionOf(q), rounding = r),
                                          ShortestHops(), hops, m).n.val
            @test at(big"0.5") === at(0.5)
        end
        g, X = PO.Graphs.path_graph(4), zeros(2, 4)
        net(q) = PO.resolve_separation(HopCount(; n = FractionOf(q)), NetworkEstimator(), X,
                                       g)
        @test net(big"0.5") == net(0.5) == HopCount(2)
    end

    @testset "each reader of a stated mode takes a `BigFloat`" begin
        X = randn(StableRNG(3041), 40, 7) ./ 100
        rd = ReturnsResult(; nx = string.(1:7), X = X)
        @test PowerSubsetSize(; p = big"0.8")(rd) === PowerSubsetSize(; p = 0.8)(rd)
        for bins in (HacineGharbiRavier(), Scott(), FreedmanDiaconis())
            x, y = X[:, 1], X[:, 2]
            for (i, z) in ((1, x), (2, y))
                @test PO.calc_num_bins(bins, big.(x), big.(z), 1, i, 40) ===
                      PO.calc_num_bins(bins, x, z, 1, i, 40)
            end
        end
    end
end
