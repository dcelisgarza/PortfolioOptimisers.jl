#=
The dependence estimators read the observation weights of their variance estimator (#2779).

`factory(ce, w)` gives the weights to `ce.ve`, and each estimator below computes its statistic
with them: the Gerber family, the Smyth-Broby family, Gerber IQ, the lower tail dependence,
Kendall's tau, Spearman's rho and the mutual information. Each weighted statistic is held to
three checks:

  - equal weights give the unweighted statistic;
  - integer frequency weights give the unweighted statistic of the sample that repeats each
    observation by its weight;
  - a zero weight gives the statistic of the sample without that observation.

Gerber IQ admits the second check only with no decay, because the decay reads the position of
an observation. The lower tail dependence admits it only when the repeated sample has no tie at
the quantile, because the unweighted estimator divides by `k` also when a tie makes the tail
larger. The unweighted values are pinned to the values of the previous release.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra

const PO = PortfolioOptimisers

function wdep_data()
    rng = StableRNG(2779)
    X = randn(rng, 60, 4) *
        [1.0 0.4 0.2 -0.3; 0.0 1.0 0.3 0.1; 0.0 0.0 1.0 0.5; 0.0 0.0 0.0 1.0] ./ 100
    # A tie in column 2, and a triple tie in column 3.
    X[7, 2] = X[9, 2]
    X[11, 3] = X[13, 3] = X[17, 3]
    return X
end
function wdep_estimators()
    sb = (SmythBroby0(), SmythBroby1(), SmythBroby2(), SmythBrobyGerber0(),
          SmythBrobyGerber1(), SmythBrobyGerber2(), SmythBrobyCount0(), SmythBrobyCount1(),
          SmythBrobyCount2())
    ests = Pair{String, Any}[]
    for a in (Gerber0(), Gerber1(), Gerber2())
        push!(ests, "Gerber $(nameof(typeof(a)))" => GerberCovariance(; stat = a))
        push!(ests, "GerberIQ $(nameof(typeof(a)))" => GerberIQCovariance(; stat = a))
    end
    for a in sb
        push!(ests, "SB $(nameof(typeof(a)))" => SmythBrobyCovariance(; stat = a))
    end
    push!(ests, "LTD" => LowerTailDependenceCovariance(; alpha = 0.1))
    push!(ests, "Kendall" => KendallCovariance())
    push!(ests, "Spearman" => SpearmanCovariance())
    for b in (HacineGharbiRavier(), Knuth(), Scott(), FreedmanDiaconis(), 6)
        for nrm in (true, false)
            push!(ests,
                  "MI $(nameof(typeof(b))) $(nrm)" =>
                      MutualInformationCovariance(; bins = b, normalise = nrm))
        end
    end
    return ests
end
repeat_rows(X, w) = X[reduce(vcat, [fill(t, w[t]) for t in eachindex(w)]), :]
function kendall_reference(x, y, w)
    s = sum(w)
    S = tx = ty = zero(s)
    for t in eachindex(x), u in eachindex(x)
        if t < u
            S += w[t] * w[u] * sign(x[t] - x[u]) * sign(y[t] - y[u])
            tx += w[t] * w[u] * (x[t] == x[u])
            ty += w[t] * w[u] * (y[t] == y[u])
        end
    end
    n0 = (s^2 - sum(abs2, w)) / 2
    return S / sqrt((n0 - tx) * (n0 - ty))
end
function spearman_reference(x, y, w)
    rk(z) = [sum(w[u] * ((z[u] < z[t]) + (z[u] == z[t]) / 2) for u in eachindex(z))
             for t in eachindex(z)]
    rx = rk(x)
    ry = rk(y)
    dx = rx .- sum(w .* rx) / sum(w)
    dy = ry .- sum(w .* ry) / sum(w)
    return sum(w .* dx .* dy) / sqrt(sum(w .* dx .^ 2) * sum(w .* dy .^ 2))
end
# A binning algorithm of a user, with the one method that the interface of `AbstractBins` asks.
struct WdepFourBins <: PortfolioOptimisers.AbstractBins end
function PortfolioOptimisers.calc_num_bins(::WdepFourBins, xj::PortfolioOptimisers.VecNum,
                                           xi::PortfolioOptimisers.VecNum, j::Integer,
                                           i::Integer, T::Integer)
    return 4
end
# A bin width rule of a user, with the one method that the interface of `AbstractBinWidthBins` asks.
struct WdepQuarterWidth <: PortfolioOptimisers.AbstractBinWidthBins end
function PortfolioOptimisers.bin_width(::WdepQuarterWidth, x::PortfolioOptimisers.VecNum)
    return (maximum(x) - minimum(x)) / 4
end

@testset "Weighted dependence statistics" begin
    X = wdep_data()
    T, N = size(X)
    ests = wdep_estimators()
    wi = rand(StableRNG(3), 1:3, T)
    Xr = repeat_rows(X, wi)

    @testset "the unweighted values of the previous release" begin
        # `(sum(rho), sum(abs2, rho), sum(sigma), sum(abs2, sigma))` of each estimator, measured
        # on the previous release. The unweighted path is the code of that release, so the
        # values agree bit for bit on one machine. The tolerance allows another processor.
        refs = [(8.025849648275278, 6.773187610991323, 0.0009748566220902031,
                 1.002008445191393e-7),
                (7.835536548279192, 6.896017202171003, 0.0009540662378968161,
                 1.0186395950487403e-7),
                (5.651707344766644, 4.494096557403256, 0.0006876247596452113,
                 6.775091956510569e-8),
                (5.55408134715356, 4.489129966251492, 0.0006771691668439955,
                 6.771867089484366e-8),
                (6.349296054439187, 4.979699820788531, 0.0007718623718806716,
                 7.459678941089133e-8),
                (6.139033476755701, 4.872637649128803, 0.0007488510755962433,
                 7.330492170678393e-8),
                (8.153118162342166, 6.961412320724855, 0.0009919068973949718,
                 1.0334277246208037e-7),
                (6.396741648072117, 5.006099106959402, 0.0007778073907193471,
                 7.500163748581358e-8),
                (5.994935181961664, 4.7073162787586025, 0.000729260715377816,
                 7.076658873315581e-8),
                (9.228552691201166, 8.512234279788593, 0.0011221209205887117,
                 1.2554604908624288e-7),
                (6.363226123449866, 5.065376616969114, 0.00077362226056365,
                 7.585125076225694e-8),
                (5.196690013272086, 4.263082593717729, 0.0006326500925669297,
                 6.449675675306811e-8),
                (8.025849648275278, 6.773187610991323, 0.0009748566220902031,
                 1.002008445191393e-7),
                (5.699574891933736, 4.518972559186911, 0.0006935064788448008,
                 6.811588592809599e-8),
                (6.442359923172319, 5.051910074374577, 0.0007832225438855682,
                 7.564340255585975e-8),
                (5.3333334227403, 4.333333333333335, 0.0006551216191060605,
                 6.612942329755281e-8),
                (5.587667137325469, 4.512016855991931, 0.0006795608142154512,
                 6.79555612333011e-8),
                (6.276683050474441, 5.053139084453427, 0.0007615751674008886,
                 7.535406767109258e-8),
                (5.38796010169969, 4.22063079224384, 0.0006535195444182718,
                 6.376879886646558e-8),
                (8.433344827974723, 11.122658264986898, 0.0007144985852574126,
                 6.684304876721391e-8),
                (5.573642091089139, 4.246239069822941, 0.0006826720396578544,
                 6.474741118402593e-8),
                (6.565177692590838, 5.724420138039315, 0.0007575265512364575,
                 6.893785240202834e-8),
                (5.953520192102872, 4.367836422285888, 0.0007260462854922406,
                 6.624574496892102e-8),
                (8.946504748385747, 9.89120922246122, 0.0008442653338159474,
                 7.306411244280895e-8),
                (6.827052175546185, 4.762868077440812, 0.0008353658286168918,
                 7.254043377365627e-8),
                (12.19237790179078, 14.72380880228171, 0.0011460795612361968,
                 1.05361030454046e-7),
                (5.956744845013587, 4.3343325509575665, 0.0007278220692506758,
                 6.59294682821027e-8),
                (9.597745808784909, 11.485887872835079, 0.0008632575335451908,
                 7.321273291738036e-8)]
        for ((k, e), r) in zip(ests, refs)
            rho = cor(e, X)
            sigma = cov(e, X)
            @test isapprox(sum(rho), r[1]; rtol = 1e-12)
            @test isapprox(sum(abs2, rho), r[2]; rtol = 1e-12)
            @test isapprox(sum(sigma), r[3]; rtol = 1e-12)
            @test isapprox(sum(abs2, sigma), r[4]; rtol = 1e-12)
        end
        # The unweighted rank statistics are the library statistics of the previous release.
        @test cor(KendallCovariance(), X) == StatsBase.corkendall(X)
        @test cor(SpearmanCovariance(), X) == StatsBase.corspearman(X)
        @test isnothing(PO.variance_observation_weights(SimpleVariance(), X))
    end

    @testset "the statistic reads the weights of `ve`" begin
        wa = aweights(rand(StableRNG(9), T) .+ 0.1)
        vw = PO.variance_observation_weights
        @test vw(SimpleVariance(; w = wa), X) === wa
        @test vw(GeneralCovariance(; w = wa), X) === wa
        @test vw(Covariance(; w = wa), X) === wa
        # A `Covariance` with no weights reads the weights of its inner estimator.
        @test vw(Covariance(; ce = GeneralCovariance(; w = wa)), X) === wa
        @test isnothing(vw(Covariance(), X))
        @test isnothing(vw(StatsBase.SimpleCovariance(), X))
        # The weights of `ve` decide the statistic, and the weights of `me` only centre it.
        e1 = GerberCovariance(; ve = SimpleVariance(; w = wa), pdm = nothing)
        @test cor(e1, X) ≈
              PO.gerber(e1, X .- mean(X; dims = 1), std(e1.ve, X; dims = 1), wa)
        e2 = GerberCovariance(; me = SimpleExpectedReturns(; w = fweights(wi)),
                              pdm = nothing)
        @test cor(e2, X) ≈
              PO.gerber(e2, X .- mean(X, fweights(wi); dims = 1), std(e2.ve, X; dims = 1),
                        nothing)
    end

    @testset "equal weights give the unweighted statistic" begin
        we = aweights(fill(0.37, T))
        for (k, e) in ests
            @test isapprox(cor(factory(e, we), X), cor(e, X); atol = 1e-12)
        end
    end

    @testset "frequency weights give the statistic of the repeated sample" begin
        for (k, e) in ests
            if startswith(k, "GerberIQ") || k == "LTD"
                continue
            end
            @test isapprox(cor(factory(e, fweights(wi)), X), cor(e, Xr); atol = 1e-12)
        end
        # Gerber IQ admits the check with no decay. The decay reads the position of an
        # observation, and the repeated sample moves the positions.
        for a in (Gerber0(), Gerber1(), Gerber2())
            e = GerberIQCovariance(; stat = a, decay = ExpGerberIQDecay(; e = 0.0, y = 0.0))
            @test isapprox(cor(factory(e, fweights(wi)), X), cor(e, Xr); atol = 1e-12)
        end
        # The lower tail dependence admits the check when the repeated sample has no tie at
        # the quantile. Two copies of each observation fill the tail of `ceil(0.1 * 120)` with
        # the two copies of the sixth smallest return.
        e = LowerTailDependenceCovariance(; alpha = 0.1)
        w2 = fill(2, T)
        @test cor(factory(e, fweights(w2)), X) == cor(e, repeat_rows(X, w2))
    end

    @testset "a zero weight drops the observation" begin
        wz = Float64.(wi)
        wz[[3, 20, 41]] .= 0
        keep = .!iszero.(wz)
        for (k, e) in ests
            if startswith(k, "GerberIQ")
                continue
            end
            @test isapprox(cor(factory(e, aweights(wz)), X),
                           cor(factory(e, aweights(wz[keep])), X[keep, :]); atol = 1e-12)
        end
    end

    @testset "the weighted rank statistics" begin
        # Real weights and a sample with many ties in both returns.
        rng = StableRNG(11)
        Xt = round.(randn(rng, 40, 3); digits = 1)
        wt = rand(rng, 40) .+ 0.1
        rk = cor(factory(KendallCovariance(), aweights(wt)), Xt)
        rs = cor(factory(SpearmanCovariance(), aweights(wt)), Xt)
        for j in 1:3, i in 1:3
            @test rk[i, j] ≈ kendall_reference(Xt[:, i], Xt[:, j], wt)
            @test rs[i, j] ≈ spearman_reference(Xt[:, i], Xt[:, j], wt)
        end
        # A weight vector times a positive scalar gives the same statistic.
        @test cor(factory(KendallCovariance(), aweights(3 * wt)), Xt) ≈ rk
        @test cor(factory(SpearmanCovariance(), aweights(3 * wt)), Xt) ≈ rs
        # A column that is constant over its observations of positive weight has no ranks.
        Xc = copy(Xt)
        Xc[:, 2] .= 0.5
        Xc[1, 2] = 9.0
        wc = copy(wt)
        wc[1] = 0
        for ce in (KendallCovariance(), SpearmanCovariance())
            rc = cor(factory(ce, aweights(wc)), Xc)
            @test all(isnan, rc[2, :])
            @test all(isnan, rc[:, 2])
            @test isapprox(rc[1, 3], cor(factory(ce, aweights(wc)), Xt)[1, 3])
        end
    end

    @testset "the weighted lower tail dependence" begin
        rho = PO.lower_tail_dependence(X, 0.1, PO.FLoops.SequentialEx(), fweights(wi))
        @test rho == transpose(rho)
        @test all(isone, diag(rho))
        @test all(x -> sqrt(eps()) <= x <= 1, rho)
        @test rho ==
              cor(factory(LowerTailDependenceCovariance(; alpha = 0.1), fweights(wi)), X)
        ex = PO.FLoops.SequentialEx()
        @test all(iszero, PO.lower_tail_dependence(X, 0.0, ex, fweights(wi)))
        @test all(iszero, PO.lower_tail_dependence(zeros(0, 3), 0.1, ex, fweights(Int[])))
        # A level above one puts every observation in the tail.
        @test all(isone, PO.lower_tail_dependence(X, 1.5, ex, fweights(wi)))
        # A level within the rounding of zero selects the smallest return of positive weight,
        # not a return that no weight holds (#2791).
        wz = ones(T)
        wz[argmin(view(X, :, 1))] = 0.0
        keep = .!iszero.(wz)
        rz = cor(factory(LowerTailDependenceCovariance(; alpha = 1e-15), aweights(wz)), X)
        @test all(isfinite, rz)
        @test rz == PO.lower_tail_dependence(X[keep, :], 1e-15, ex, aweights(wz[keep]))
    end

    @testset "the weighted rank and tail kernels take the type of their data" begin
        # A `Float32` sample under `Float32` weights stays `Float32`, and integer frequency
        # weights take the type of the returns (#2803).
        X32 = Float32.(X)
        w32 = aweights(Float32.(wi))
        ex = PO.FLoops.SequentialEx()
        for f in (PO.kendall_tau, PO.spearman_rho)
            @test eltype(f(X32, w32)) === Float32
            @test eltype(f(X32, fweights(wi))) === Float32
            @test isapprox(f(X32, w32), f(X, aweights(Float64.(wi))); rtol = 1e-5)
        end
        r32 = PO.lower_tail_dependence(X32, 0.1f0, ex, w32)
        @test eltype(r32) === Float32
        @test r32 ≈ PO.lower_tail_dependence(X, 0.1, ex, fweights(wi))
    end

    @testset "the weighted lower tail quantile allows the rounding of the weight sum" begin
        # Equal weights select the order statistic of `fraction_ceil` up to the rounding of the
        # sums, at the scale of the sum and in the type in which the sums round (#2803). Each
        # level below is `k / T`, where `k` copies of the weight fall short of `alpha * s` by more
        # than `T * eps(one(s))`.
        Xn = randn(StableRNG(3), 60, 3)
        ex = PO.FLoops.SequentialEx()
        same(Xa, a, w) = isapprox(PO.lower_tail_dependence(Xa, a, ex, w),
                                  PO.lower_tail_dependence(Xa, a); atol = 1e-5)
        for (v, k) in ((300.0, 23), (300.0, 31), (0.7, 45), (0.7, 39))
            @test same(Xn, k / 60, aweights(fill(v, 60)))
        end
        # `Float32` weights under the default `Float64` level sum in `Float64`.
        X32 = Float32.(Xn)
        @test all(k -> same(X32, k / 60, aweights(fill(0.7f0, 60))), 1:59)
        # A `Rational` level with integer frequency weights has an exact level.
        e = LowerTailDependenceCovariance(; alpha = 1 // 10)
        w2 = fill(2, 60)
        @test cor(factory(e, fweights(w2)), Xn) ==
              cor(factory(LowerTailDependenceCovariance(; alpha = 0.1), fweights(w2)), Xn)
    end

    @testset "the weighted bin rules" begin
        rng = StableRNG(5)
        x = randn(rng, 50)
        w = aweights(rand(rng, 50) .+ 0.1)
        n = PO.observation_weight_count(w, 50)
        @test PO.bin_width(Scott(), x, w) ≈
              std(x, w; corrected = false) * cbrt(24 * sqrt(pi) / n)
        q = quantile(x, w, [0.25, 0.75])
        @test PO.bin_width(FreedmanDiaconis(), x, w) ≈ 2 * (q[2] - q[1]) / cbrt(n)
        # A zero interquartile range gives five bins over the range, as without weights.
        xz = [zeros(40); randn(rng, 10)]
        wz = aweights(fill(0.5, 50))
        @test PO.bin_width(FreedmanDiaconis(), xz, wz) ≈ (maximum(xz) - minimum(xz)) / 5
        @test iszero(PO.bin_width(Knuth(), fill(2.0, 10), aweights(fill(0.5, 10))))
        # A constant pair has no correlation, and one bin holds it.
        c = fill(1.0, 50)
        @test PO.calc_num_bins(HacineGharbiRavier(), c, c, 1, 1, n, w) == 1
        # A pair of equal columns has the correlation one of the unweighted count.
        @test PO.calc_num_bins(HacineGharbiRavier(), x, x, 1, 1, 50, aweights(ones(50))) ==
              PO.calc_num_bins(HacineGharbiRavier(), x, x, 1, 1, 50)
        @test PO.calc_num_bins(HacineGharbiRavier(), x, -x, 1, 2, 50, aweights(ones(50))) ==
              PO.calc_num_bins(HacineGharbiRavier(), x, -x, 1, 2, 50)
        # A rule that defines the unweighted method alone keeps its unweighted use, and
        # refuses observation weights.
        @test PO.calc_num_bins(WdepQuarterWidth(), x, -x, 1, 2, 50) == 4
        @test PO.calc_num_bins(WdepQuarterWidth(), x, -x, 1, 2, 50, nothing) == 4
        @test_throws MethodError PO.calc_num_bins(WdepQuarterWidth(), x, -x, 1, 2, 50, w)
        # The mutual information reads the unweighted method of a rule of a user.
        Xb = [x -x x .^ 2]
        @test PO.mutual_info(Xb, WdepFourBins(), true, nothing) ==
              PO.mutual_info(Xb, 4, true, nothing)
        @test all(isfinite, PO.mutual_info(Xb, WdepQuarterWidth(), true, nothing))
        @test_throws MethodError PO.mutual_info(Xb, WdepFourBins(), true, nothing, w)
    end

    @testset "the effective number of observations reads the weights" begin
        wa = aweights(rand(StableRNG(8), T) .+ 0.1)
        kish = sum(wa)^2 / sum(abs2, wa)
        for (k, e) in ests
            @test PO.effective_observation_count(e, X) == T
            @test PO.effective_observation_count(factory(e, fweights(wi)), X) == sum(wi)
            @test PO.effective_observation_count(factory(e, wa), X) ≈ kish
        end
        # A rule in `oc` counts the decay times the weights.
        ce = GerberIQCovariance(; oc = KishObservationCount())
        d = PO.regenerate_decay(ce.decay, X).(T, 1:T)
        @test PO.effective_observation_count(ce, X) ≈ sum(d)^2 / sum(abs2, d)
        dw = d .* wa
        @test PO.effective_observation_count(factory(ce, wa), X) ≈ sum(dw)^2 / sum(abs2, dw)
    end

    @testset "the weighted mutual information of a gapped sample" begin
        Xg = copy(X)
        Xg[5:10, 2] .= NaN
        wg = aweights(Float64.(wi))
        keep = setdiff(1:T, 5:10)
        mg = PO.mutual_info(Xg, 6, true, PO.gapped_columns(Xg), wg)
        @test mg[1, 2] ≈
              PO.mutual_info(X[keep, :], 6, true, nothing, aweights(Float64.(wi[keep])))[1,
                                                                                         2]
        # A pair whose complete rows all have zero weight has no histogram.
        wv = Float64.(wi)
        wv[setdiff(1:T, 5:10)] .= 0
        ex, ey, mi = PO.pair_entropies(6, PO.gapped_columns(Xg), Xg, 2, 1, aweights(wv))
        @test isnan(ex) && isnan(ey) && isnan(mi)
        # A histogram reads `StatsBase.AbstractWeights`, and refuses a plain vector.
        @test_throws MethodError PO.mutual_info(X, Knuth(), false, nothing, Float64.(wi))
    end
end
