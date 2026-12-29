#=
The number type of the observation weights, and of a number that the library rounds.

  - Integer weights whose sum squares above `typemax(Int)` gave a wrapped count and a wrapped
    dependence, with no message (#3044). A negative difference of two unsigned counts wrapped
    at every scale.
  - Weights that store a range raised a `MethodError` where a mask cut them (#3047).
  - `BigFloat` has no `round` for the modes that send a half up, so an exponentially weighted
    estimator with a `BigFloat` decay did not construct (#3041).

The references of the Kish count, the divisor of probability weights, Kendall, Spearman, the
distance covariance, the Gerber statistics, the lower tail dependence and the bin rule come from
exact arithmetic, `Rational{BigInt}` or `BigFloat`. The Smyth-Broby statistics, Gerber IQ and the
mutual information read the same weights in `Float64` as their reference.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra

const PO = PortfolioOptimisers

const WNT_KINDS = (aweights, fweights, pweights)
function wnt_returns()
    # The last column depends on the first one with a negative sign, so the discordant pairs
    # weigh more than the concordant ones.
    X = randn(StableRNG(3044), 60, 4) *
        [1.0 0.5 0.2 -0.8; 0.0 1.0 0.4 0.0; 0.0 0.0 1.0 0.0; 0.0 0.0 0.0 0.5] ./ 100
    # A tie in one column, and a tie in two columns at the same rows.
    X[7, 2] = X[9, 2]
    X[11, 1] = X[13, 1]
    X[11, 3] = X[13, 3]
    return X
end
# Weights of the scale of a count, and large weights of each machine type that are a multiple
# of them. The square of the sum leaves `Int64` for each large vector.
wnt_base() = rand(StableRNG(3047), 1:20, 60)
function wnt_large(b)
    return (Int32.(b .* 10^8), UInt32.(b .* 10^8), b .* 10^8, UInt64.(b .* 10^8),
            b .* 10^12)
end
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
# The midrank of an observation of weight `w` is the weight below it plus half the weight of its
# ties.
function exact_spearman(x, y, w)
    v = big.(w) .// 1
    s = sum(v)
    ranks(z) = [sum(v[z .< a]; init = big(0) // 1) + sum(v[z .== a]) / 2 for a in z]
    centred(q) = q .- dot(v, q) / s
    rx, ry = centred(ranks(x)), centred(ranks(y))
    return Float64(BigFloat(sum(v .* rx .* ry)) /
                   sqrt(BigFloat(sum(v .* rx .^ 2)) * BigFloat(sum(v .* ry .^ 2))))
end
function exact_gerber(alg, x, y, tx, ty, w)
    v = big.(w)
    cx, cy = (x .>= tx) .- (x .<= -tx), (y .>= ty) .- (y .<= -ty)
    d = dot(v, cx .* cy)
    if alg isa Gerber2
        return Float64(d / sqrt(BigFloat(dot(v, abs.(cx))) * dot(v, abs.(cy))))
    end
    den = alg isa Gerber0 ? dot(v, abs.(cx .* cy)) : dot(v, max.(abs.(cx), abs.(cy)))
    return Float64(d // den)
end
function exact_tail(x, y, alpha, w)
    v = big.(w)
    function tail(z)
        o = sortperm(z)
        return z .<= z[o[findfirst(>=(alpha * sum(v)), cumsum(v[o]))]]
    end
    a, c = tail(x), tail(y)
    return Float64(sum(v[a .& c]; init = big(0)) / sqrt(BigFloat(sum(v[a])) * sum(v[c])))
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
        @test PO.widen_if_integer(UInt32) === PO.widen_if_integer(UInt64) === Int128
        @test PO.widen_if_integer(BigInt) === PO.widen_if_integer(UInt128) === BigInt
        @test PO.widen_if_integer(Float32) === Float32
        @test PO.widen_if_integer(Rational{Int}) === Rational{Int}
        @test PO.widen_if_integer(3) === Int128(3)
        @test PO.widen_if_integer(0.5) === 0.5
        x = [0.5, 1.5]
        @test PO.widen_if_integer(x) === x
        @test PO.widen_if_integer(Int32[1, 2]) isa Vector{Int128}
        # A vector of an abstract integer type converts each element.
        @test PO.widen_if_integer(Integer[1, 0x02]) isa Vector{Int128}
        @test PO.widen_if_integer(Integer[1, big(2)]) == [1, 2]
        # So does a vector of an abstract type that can hold an integer, and an empty one of an
        # abstract type returns itself.
        @test PO.widen_if_integer(Real[1, 2]) isa Vector{Int128}
        @test PO.widen_if_integer(Real[1, 0.5]) == [1, 0.5]
        # A vector of an abstract type that holds no integer returns itself, so its sums keep their
        # bits.
        for e in (Integer[], Real[], Float64[], Real[0.5, 1.5], AbstractFloat[0.5f0, 1.5])
            @test PO.widen_if_integer(e) === e
        end
        @test @inferred(PO.widen_if_integer(Int[])) isa Vector{Int128}
        @test @inferred(PO.widen_if_integer(x)) === x
        for S in (Bool, Int32, Int64, UInt8, UInt16, UInt32)
            @test PO.signed_if_integer(S) === Int64
        end
        @test PO.signed_if_integer(UInt64) === Int128
        @test PO.signed_if_integer(UInt128) === PO.signed_if_integer(BigInt) === BigInt
        @test PO.signed_if_integer(Float32) === Float32
        @test PO.signed_if_integer(0x03) === 3
        @test PO.signed_if_integer(0.5) === 0.5
        @test PO.weight_product_root(0.5, 0.5) === 0.5
        @test PO.weight_product_root(3, 12) === 6.0
        @test PO.weight_product_root(Int128(10)^20, Int128(10)^20) ≈ 1e20
    end

    @testset "the Kish count of large integer weights" begin
        for v in wnt_large(b), kind in WNT_KINDS
            w = kind(v)
            n = Float64(exact_kish(v))
            @test sum(w) isa Union{Int64, UInt64}
            @test PO.weight_observation_count(KishObservationCount(), w) ≈ n
            if kind !== fweights
                @test PO.observation_weight_count(w, T) ≈ n
                @test sum(PO.kish_frequency_weights(w)) ≈ n
                @test PO.simple_variance_count(w, false, trues(T)).n ≈ n
            end
        end
        # Integers in a vector of an abstract type are exact too, and no weights are worth no
        # number of observations.
        v = [3, 1, 4, 1, 5, 9, 2, 6] .* 10^9
        w = aweights(Real[v...])
        @test eltype(w) === Real
        @test PO.weight_observation_count(KishObservationCount(), w) ≈
              Float64(exact_kish(v))
        @test sum(PO.kish_frequency_weights(w)) ≈ Float64(exact_kish(v))
        Y = X[1:8, 1:2]
        @test PO.kendall_tau(Y, w) ≈ PO.kendall_tau(Y, aweights(float.(v)))
        for e in (Int[], Integer[], Real[], Float64[])
            @test isnan(PO.weight_observation_count(KishObservationCount(), aweights(e)))
        end
        # A 128-bit integer gives the floating-point type of its sum, and not a `BigFloat`.
        for S in (Int128, UInt128)
            w = aweights(S.(v))
            n = PO.weight_observation_count(KishObservationCount(), w)
            @test n isa Float64 && n ≈ Float64(exact_kish(v))
            @test eltype(PO.kish_frequency_weights(w)) === Float64
            p = pweights(S.(v))
            @test PO.weighted_moment_correction(p, true) isa Float64
            d = PO.calc_dcov2(ones(8, 8), ones(8, 8), w)
            @test d isa Float64 && d ≈ 1
        end
        # Weights of the scale of a count, and weights in floating point, keep their bits, and
        # exact weights stay exact.
        old(w) = sum(w)^2 / sum(abs2, w)
        for w in (aweights(b), aweights(b / 7), aweights(Float32.(b)), b, b / 7)
            @test PO.weight_observation_count(KishObservationCount(), w) === old(w)
        end
        @test PO.weight_observation_count(KishObservationCount(), b .// 7) === old(b .// 7)
    end

    @testset "a count of unsigned weights subtracts" begin
        for S in (UInt8, UInt16, UInt32, UInt64)
            w = fweights(S[1, 2, 3])
            @test PO.observation_weight_count(w, 3) - 7 == -1
            @test PO.replicated_observation_count(w, 3) - 7 == -1
            @test PO.simple_variance_count(w, true, trues(3)).n - 7 == -1
            for kind in WNT_KINDS
                @test PO.comovement_gram([1 -1; 0 1; -1 0], kind(S[1, 2, 3])) ==
                      [4 -1; -1 3]
            end
            x, y = [1.0, 2.0, 3.0, 4.0], [4.0, 3.0, 1.0, 2.0]
            v = S[1, 2, 3, 4]
            @test PO.kendall_tau([x y], v)[1, 2] ≈ exact_kendall(x, y, v)
            @test PO.kendall_tau([x y], v)[1, 2] < 0
        end
        # The counts of `Int64` weights keep their type.
        @test PO.observation_weight_count(fweights(b), T) === sum(b)
        @test eltype(PO.comovement_gram([1 -1; 0 1], aweights([1, 2]))) === Int
        @test eltype(PO.comovement_gram([1 -1; 0 1], aweights(Float32[1, 2]))) === Float32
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
            rs = cor(PO.factory(SpearmanCovariance(), w), X)
            # A level of `1 // 5` has an exact product with the sum.
            ld = cor(PO.factory(LowerTailDependenceCovariance(; alpha = 1 // 5), w), X)
            for j in 1:4, i in 1:4
                x, y = X[:, i], X[:, j]
                @test tau[i, j] ≈ exact_kendall(x, y, v)
                @test rs[i, j] ≈ exact_spearman(x, y, v)
                @test ld[i, j] ≈ max(exact_tail(x, y, 1 // 5, v), sqrt(eps()))
            end
            @test tau[1, 4] < 0
            # The divisor of frequency weights reads their scale, so the thresholds are those of
            # the same weights in `Float64`. The statistic centres each column on its weighted
            # mean before it reads the thresholds.
            vf = Float64.(v)
            Xc = X .- vf' * X / sum(vf)
            for alg in (Gerber0(), Gerber1(), Gerber2())
                ce = PO.factory(GerberCovariance(; stat = alg, pdm = nothing), w)
                th = ce.t * std(PO.factory(GerberCovariance(), kind(vf)).ve, X; dims = 1)
                g = cor(ce, X)
                @test g[1, 4] < 0
                for j in 1:4, i in 1:4
                    @test g[i, j] ≈ exact_gerber(alg, Xc[:, i], Xc[:, j], th[i], th[j], v)
                end
            end
            A = PO.calc_centred_dists(abs.(X[:, 1] .- X[:, 1]'), aweights(Float64.(v)))
            B = PO.calc_centred_dists(abs.(X[:, 2] .- X[:, 2]'), aweights(Float64.(v)))
            @test PO.calc_dcov2(A, B, w) ≈ exact_dcov2(A, B, v)
            # The reference holds the same weights in `Float64`. The divisor of frequency weights
            # reads their scale, so weights of another scale can move a threshold.
            wf = kind(Float64.(v))
            for ce in (DistanceCovariance(), SpearmanCovariance(), GerberCovariance(),
                       GerberCovariance(; stat = Gerber0()), GerberCovariance(; stat = Gerber2()),
                       GerberIQCovariance(), SmythBrobyCovariance(),
                       SmythBrobyCovariance(; stat = SmythBrobyGerber1()),
                       SmythBrobyCovariance(; stat = SmythBrobyCount1()),
                       LowerTailDependenceCovariance(; alpha = 0.2))
                @test cor(PO.factory(ce, w), X) ≈ cor(PO.factory(ce, wf), X)
            end
        end
        # The statistic of weights of the scale of a count keeps its bits in each type.
        k = PO.kendall_tau(X, Float64.(b))
        @test PO.kendall_tau(X, b) == PO.kendall_tau(X, Int32.(b)) == k
        # An abstract element type gives the statistic of its values.
        bi = Integer[b...]
        @test PO.kendall_tau(X, bi) == k
        @test eltype(PO.kendall_tau(X, bi)) === eltype(PO.spearman_rho(X, bi)) === Float64
        @test PO.spearman_rho(X, bi) == PO.spearman_rho(X, b)
        for kind in WNT_KINDS, ce in (KendallCovariance(), LowerTailDependenceCovariance())
            @test cor(PO.factory(ce, kind(bi)), X) == cor(PO.factory(ce, kind(b)), X)
        end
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
        # The two forms of the rule near the end of the range of `Int64`.
        y = X[:, 2]
        for n in (4 * 10^17, 10^18)
            z = cbrt(8 + 324 * big(n) + 12 * sqrt(BigFloat(36 * big(n) + 729 * big(n)^2)))
            # The rounded count can differ by one at a scale of 1e6 bins.
            @test abs(PO.calc_num_bins(HacineGharbiRavier(), x, x, 1, 1, n) -
                      (z / 6 + 2 / (3 * z) + big(1) / 3)) <= 1
            m = sqrt(1 + sqrt(1 + 24 * big(n) / (1 - big(cor(x, y))^2))) / sqrt(big(2))
            @test abs(PO.calc_num_bins(HacineGharbiRavier(), x, y, 1, 2, n) - m) <= 1
        end
        H = [40 3 1; 2 50 7; 0 5 60]
        @test PO.intrinsic_mutual_info(H * 10^9) ≈ PO.intrinsic_mutual_info(H)
        @test PO.intrinsic_mutual_info(H) ≈ PO.intrinsic_mutual_info(Float64.(H))
    end

    @testset "the default bin rule of a matrix" begin
        # The diagonal of each matrix reads the form for equal columns.
        x = X[:, 1]
        @test PO.calc_num_bins(HacineGharbiRavier(), x, x, 1, 1, 60) === 6
        @test diag(cor(MutualInformationCovariance(), X)) ≈ ones(4)
        # A constant second column asks for one bin, so the first column gives the count.
        for bins in (Scott(), FreedmanDiaconis())
            @test PO.calc_num_bins(bins, x, fill(0.01, T), 1, 2) ===
                  PO.calc_num_bins(bins, x, x, 1, 1)
        end
        for v in (b, UInt8.(b)), kind in WNT_KINDS
            ce = PO.factory(MutualInformationCovariance(), kind(v))
            @test cor(ce, X) ≈
                  cor(PO.factory(MutualInformationCovariance(), kind(Float64.(v))), X)
        end
    end

    @testset "the likelihood of an elastic net under frequency weights" begin
        S = PO.StatsAPI
        fit_of(v) = S.fit(Lasso(; w = fweights(v)), X[:, 2:4], X[:, 1])
        m = fit_of(b)
        @test S.nobs(m) === sum(b)
        for U in (UInt8, UInt16, UInt32, UInt64)
            mu = fit_of(U.(b))
            @test S.nobs(mu) == sum(b)
            for f in (S.loglikelihood, S.aic, S.aicc, S.bic)
                @test f(mu) ≈ f(m)
            end
        end
        @test S.nobs(S.fit(Lasso(), X[:, 2:4], X[:, 1])) === T
    end

    @testset "weights that store a range" begin
        f = trues(T)
        f[5:9] .= false
        Xg = copy(X)
        Xg[5:9, 2] .= NaN
        for kind in WNT_KINDS
            # A float sum over a range can take another path of the CPU than the sum of a
            # vector, so a value that is such a sum takes a tolerance.
            r, v = kind(1:T), kind(collect(1:T))
            for corrected in (true, false), m in (f, trues(T))
                c, cv = PO.simple_variance_count(r, corrected, m),
                        PO.simple_variance_count(v, corrected, m)
                @test c.n == cv.n
                @test c.m == cv.m
            end
            for bins in (HacineGharbiRavier(), 6)
                @test mutual_info_of(bins, r, X) ≈ mutual_info_of(bins, v, X)
                @test isapprox(PO.mutual_info(Xg, bins, true, PO.gapped_columns(Xg), r),
                               PO.mutual_info(Xg, bins, true, PO.gapped_columns(Xg), v);
                               nans = true)
            end
            for ce in (KendallCovariance(), SpearmanCovariance(), DistanceCovariance(),
                       GerberCovariance(), LowerTailDependenceCovariance(; alpha = 0.2))
                @test cor(PO.factory(ce, r), X) ≈ cor(PO.factory(ce, v), X)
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
            e, eb = E(; decay = d), E(; decay = db)
            @test eb.min_obs(eb.decay) === e.min_obs(e.decay) === 7
            dn = HalfLifeWarmup(; rounding = RoundDown)
            @test E(; decay = db, min_obs = dn).min_obs(db) === 6
        end
        for E in (RegimeAdjustedExpWeightedVariance, RegimeAdjustedExpWeightedCovariance)
            e, eb = E(; decay = d), E(; decay = db)
            @test eb.min_obs(eb.decay) === e.min_obs(e.decay) === 7
            @test eb.regime_min_obs(eb.decay) === e.regime_min_obs(e.decay) === 3
        end
        # The slower of the two decays sets the warm-up.
        @test PO.warmup_count(RegimeAdjustedExpWeightedCovariance(; decay = d,
                                                                  cor_decay = big"0.95")) ===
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
        # On a path of five nodes the hops from the first node are 1:4, with the median 2.5.
        ape, g5, X5 = WalkProfilePanel(), PO.Graphs.path_graph(5), zeros(2, 5)
        walk(q) = PO.resolve_separation(HopCount(; n = FractionOf(q)), ape, X5, g5, [1])
        @test walk(big"0.5") == walk(0.5) == HopCount(3)
    end

    @testset "each reader of a stated mode takes a `BigFloat`" begin
        X = randn(StableRNG(3041), 40, 7) ./ 100
        rd = ReturnsResult(; nx = string.(1:7), X = X)
        @test PowerSubsetSize(; p = big"0.8")(rd) === PowerSubsetSize(; p = 0.8)(rd)
        # A count of 6.5 observations of an L-moment.
        lm, w = LinearMoment(; k = 3), aweights(ones(7))
        for r in (RoundNearestTiesUp, RoundNearestTiesAway, RoundDown)
            d(n) = PO.fractional_count_distortion(RoundedCount(; rounding = r), lm, w, n,
                                                  :owa)
            @test PO.distortion_value(d(big"6.5"), 0.3) ≈ PO.distortion_value(d(6.5), 0.3)
        end
        for bins in (HacineGharbiRavier(), Scott(), FreedmanDiaconis())
            x, y = X[:, 1], X[:, 2]
            for (i, z) in ((1, x), (2, y))
                @test PO.calc_num_bins(bins, big.(x), big.(z), 1, i, 40) ===
                      PO.calc_num_bins(bins, x, z, 1, i, 40)
            end
        end
    end
end
