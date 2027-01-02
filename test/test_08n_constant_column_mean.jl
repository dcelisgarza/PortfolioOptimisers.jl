#=
The sample mean of a constant column is the constant, bit for bit, so its variance and its
covariances are exactly zero (#2869). The sum of a constant divided by the count can miss the
constant by one unit in the last place. The variance was then about `1e-38`, and a reader that
divides by it, or solves with it, read rounding noise as risk.

The constant of each test is one that rounds at the size of the sample, which `rounding_constant`
finds at run time. So each test reaches the case on every machine.
=#
using Test, PortfolioOptimisers, Statistics, StatsBase, StableRNGs, LinearAlgebra, Clarabel
using CovarianceEstimation: LinearShrinkage, DiagonalCommonVariance, DiagonalUnequalVariance

const CCM = PortfolioOptimisers

# A covariance estimator that returns the matrix it holds.
struct ConstantColumnMatrix{T} <: PortfolioOptimisers.AbstractCovarianceEstimator
    sigma::T
end
function Statistics.cov(ce::ConstantColumnMatrix, ::PortfolioOptimisers.MatNum; kwargs...)
    return ce.sigma
end

# A variance estimator that returns the array it holds, as an estimator of a user can.
struct StoredDeviation{T} <: PortfolioOptimisers.AbstractVarianceEstimator
    sd::T
end
function Statistics.std(ve::StoredDeviation, ::PortfolioOptimisers.MatNum; kwargs...)
    return ve.sd
end

# A covariance estimator that cannot fit any values.
struct SingularColumnCovariance <: PortfolioOptimisers.AbstractCovarianceEstimator end
function Statistics.cov(::SingularColumnCovariance, ::PortfolioOptimisers.MatNum; kwargs...)
    return throw(PortfolioOptimisers.SingularFitError("no covariance"))
end

# A covariance estimator that raises an error that is no cause of a fit.
struct DomainColumnCovariance <: PortfolioOptimisers.AbstractCovarianceEstimator end
function Statistics.cov(::DomainColumnCovariance, ::PortfolioOptimisers.MatNum; kwargs...)
    return throw(DomainError(0, "no covariance"))
end

# A covariance estimator whose fit the user interrupts.
struct InterruptedColumnCovariance <: PortfolioOptimisers.AbstractCovarianceEstimator end
function Statistics.cov(::InterruptedColumnCovariance, ::PortfolioOptimisers.MatNum;
                        kwargs...)
    return throw(InterruptException())
end

# A covariance estimator that counts its fits.
struct CountedColumnCovariance <: PortfolioOptimisers.AbstractCovarianceEstimator
    fits::Base.RefValue{Int}
end
function Statistics.cov(ce::CountedColumnCovariance, X::PortfolioOptimisers.MatNum;
                        kwargs...)
    ce.fits[] += 1
    return cov(Covariance(), X; kwargs...)
end

# An estimator of another package, which returns the covariance matrix it holds.
struct ForeignCovariance{T} <: StatsBase.CovarianceEstimator
    sigma::T
end
function Statistics.cov(ce::ForeignCovariance, ::AbstractMatrix; kwargs...)
    return copy(ce.sigma)
end

# A value whose plain and weighted means miss it, over every count and weight of `cases`.
function rounding_constant(T::Integer, ws...)
    return first(c
                 for c in (1:9999) .* 1e-5
                 if mean(fill(c, T)) != c &&
                        mean(fill(c, T, 1); dims = 1)[1] != c &&
                        all(w -> mean(fill(c, T), w) != c &&
                                 mean(fill(c, T, 1), w; dims = 1)[1] != c, ws))
end
function constant_fixture(; T = 250, N = 12)
    rng = StableRNG(2869)
    F = 0.008 .* randn(rng, T, 3)
    X = F * (0.5 .+ 0.5 .* randn(rng, 3, N)) .+ 0.01 .* randn(rng, T, N) .+ 0.0004
    w = AnalyticWeights(collect(eweights(1:T, 0.02; scale = true)))
    c = rounding_constant(T, w)
    return (; F, X, w, c, T, N, Xc = hcat(X[:, 1:4], fill(c, T), X[:, 5:end]),
            keep = setdiff(1:(N + 1), 5))
end

@testset "The mean of a constant is the constant (#2869)" begin
    (; X, Xc, w, c, T, keep) = constant_fixture()
    @testset "The helpers" begin
        @test CCM.constant_row([2.0, 2.0]) == 1
        @test isnothing(CCM.constant_row([2.0, 3.0]))
        @test isnothing(CCM.constant_row(Float64[]))
        @test CCM.constant_row((2.0, 2.0)) == 1
        # The weights of zero do not count, and with no positive weight no row counts.
        @test CCM.constant_row([9.0, 2.0, 2.0, 7.0], [0, 1, 1, 0]) == 2
        @test CCM.constant_row([9.0, 2.0, 7.0], [false, true, false]) == 2
        @test isnothing(CCM.constant_row([9.0, 2.0, 3.0], [0, 1, 1]))
        @test isnothing(CCM.constant_row([2.0, 2.0], [0, 0]))
        # A negative weight counts, and weights that sum to zero give no mean.
        @test CCM.constant_row([2.0, 2.0], [-1, 3]) == 1
        @test isnothing(CCM.constant_row([2.0, 2.0], [1, -1]))
        wn = StatsBase.weights([1.0, 1.0, -0.5])
        @test CCM.sample_mean([1.0, 1.0, 2.0], wn) === mean([1.0, 1.0, 2.0], wn)
        @test CCM.sample_mean([1.0 0.3; 1.0 0.3; 2.0 0.3], wn) ==
              [mean([1.0, 1.0, 2.0], wn) 0.3]
        @test isnan(CCM.sample_mean([0.3, 0.3], StatsBase.weights([1.0, -1.0])))
        @test isnan(CCM.sample_mean(Float64[]))
        @test CCM.sample_mean(fill(c, T)) === c
        @test CCM.sample_mean(ntuple(_ -> 0.1, 3)) === 0.1
        @test CCM.sample_mean(fill(c, T), w) === c
        @test eltype(CCM.sample_mean(fill(0.1f0, T, 2))) === Float32
        @test CCM.sample_mean([1, 1, 1]) === 1.0
    end
    @testset "Every other column keeps its bits" begin
        for (M, d) in ((Xc, 1), (permutedims(Xc), 2))
            for (mu, ref) in ((CCM.sample_mean(M; dims = d), mean(M; dims = d)),
                              (CCM.sample_mean(M, w; dims = d), mean(M, w; dims = d)))
                @test size(mu) == size(ref)
                @test mu[keep] == ref[keep]
                @test mu[5] === c && ref[5] != c
            end
        end
        @test CCM.sample_mean(X[:, 1]) === mean(X[:, 1])
        @test CCM.sample_mean(X[:, 1], w) === mean(X[:, 1], w)
        @test cov(Covariance(), X) == cov(StatsBase.SimpleCovariance(; corrected = true), X)
    end
    # The series of the issue: three constant assets, one of which rounds.
    for R in (repeat([0.01 0.02 0.03], 40), repeat([1 / 3 2 / 3 1.0], 40))
        @test mean(SimpleExpectedReturns(), R) == R[1:1, :]
        @test iszero(cov(Covariance(), R))
        @test iszero(var(SimpleVariance(), R))
    end
end

@testset "The variance of a constant column is exactly zero (#2869)" begin
    (; X, Xc, w, c, T, N, keep) = constant_fixture()
    zero_row(S) = iszero(S[5, :]) && iszero(S[:, 5])
    @testset "$(nameof(typeof(ce))), $name" for (name, wi) in
                                                ("no weights" => nothing, "weights" => w),
                                                ce in (GeneralCovariance(; w = wi),
                                                       Covariance(; w = wi),
                                                       Covariance(; w = wi,
                                                                  deviation = DownsideDeviation()),
                                                       PortfolioOptimisersCovariance(;
                                                                                     ce = Covariance(;
                                                                                                     w = wi)))

        for S in (cov(ce, Xc), cov(ce, permutedims(Xc); dims = 2))
            @test zero_row(S)
            @test isapprox(S[keep, keep], cov(ce, X); rtol = 1e-10)
        end
    end
    @testset "The other columns keep their bits" begin
        for wi in (nothing, w)
            sc = StatsBase.SimpleCovariance(; corrected = true)
            ref = isnothing(wi) ? cov(sc, Xc) : cov(sc, Xc, wi)
            @test cov(Covariance(; w = wi), Xc)[keep, keep] == ref[keep, keep]
            @test var(SimpleVariance(; w = wi), Xc)[:, keep] ==
                  var(SimpleVariance(; w = wi), X)
            @test mean(SimpleExpectedReturns(; w = wi), Xc)[:, keep] ==
                  mean(SimpleExpectedReturns(; w = wi), X)
        end
    end
    @testset "The variance estimator" begin
        for wi in (nothing, w), ve in (SimpleVariance(; w = wi), Covariance(; w = wi))
            @test iszero(var(ve, Xc)[5])
            @test iszero(std(ve, Xc)[5])
        end
        for wi in (nothing, w)
            @test iszero(var(SimpleVariance(; w = wi), fill(c, T)))
            @test iszero(std(SimpleVariance(; w = wi), fill(c, T)))
        end
        # A centre of the caller stays.
        @test var(SimpleVariance(), fill(c, T); mean = 2 * c) > 0
        @test cov(Covariance(), Xc; mean = zeros(1, N + 1))[5, 5] > 0
    end
    @testset "Observations of zero weight do not count" begin
        Xz = copy(Xc)
        Xz[1:50, 5] .= 7.0
        wz = AnalyticWeights([zeros(50); w[51:end]])
        @test mean(SimpleExpectedReturns(; w = wz), Xz)[5] === c
        @test zero_row(cov(Covariance(; w = wz), Xz))
        # One observation of positive weight is its own mean.
        w1 = AnalyticWeights([zeros(T - 1); 0.7])
        @test vec(mean(SimpleExpectedReturns(; w = w1), X)) == X[end, :]
    end
    @testset "A gap" begin
        Xg = copy(Xc)
        Xg[1:20, 5] .= NaN
        Xg[30:40, 1] .= NaN
        cg = rounding_constant(T - 20, AnalyticWeights(w[21:end]))
        Xg[21:end, 5] .= cg
        for wi in (nothing, w)
            ce = Covariance(; w = wi, cvg = CoveragePolicy())
            me = SimpleExpectedReturns(; w = wi, cvg = CoveragePolicy())
            @test mean(me, Xg)[5] === cg
            @test zero_row(cov(ce, Xg))
            @test iszero(var(SimpleVariance(; w = wi, cvg = CoveragePolicy()), Xg)[5])
            @test iszero(var(SimpleVariance(; w = wi, cvg = CoveragePolicy()), Xg[:, 5]))
        end
    end
    @testset "The online arm agrees" begin
        ce, me, ve = Covariance(), SimpleExpectedReturns(), SimpleVariance()
        for rows in (1:100, 101:T)
            ce = partial_fit!(ce, Xc[rows, :])
            me = partial_fit!(me, Xc[rows, :])
            ve = partial_fit!(ve, Xc[rows, :])
        end
        @test vec(mean(me))[5] === c
        @test zero_row(cov(ce))
        @test iszero(vec(var(ve))[5])
    end
    @testset "The state of the co-moments" begin
        _, mu, M2, M3, _ = CCM.comoment_block(Xc[:, 4:6])
        @test mu[2] === c
        @test iszero(M2[2, :]) && iszero(M3[2, :])
    end
    @testset "An estimator of another package keeps its centre" begin
        ce = StatsBase.SimpleCovariance(; corrected = true)
        ls = LinearShrinkage(DiagonalUnequalVariance())
        @test isnothing(CCM.covariance_centre(ls, X, nothing, nothing))
        @test CCM.covariance_centre(ce, X, nothing, 1.0) === 1.0
        @test CCM.covariance_centre(ce, Xc, nothing, nothing)[5] === c
    end
end

@testset "The Gerber covariances give a constant column a variance of zero (#3092)" begin
    (; X, Xc, w, c, T, N, keep) = constant_fixture()
    zero_row(S) = iszero(S[5, :]) && iszero(S[:, 5])
    # The repair of a matrix that is not positive definite can leave round-off in the row.
    unit_row(R) = isone(R[5, 5]) && all(abs.(R[5, keep]) .< 1e-12)
    wv = SimpleVariance(; w = w, me = SimpleExpectedReturns(; w = w))
    family(; kw...) = (GerberCovariance(; kw...), GerberIQCovariance(; kw...),
                       SmythBrobyCovariance(; kw...))
    @testset "$(nameof(typeof(ce))), $(nameof(typeof(ce.stat))), $name" for (name, ve) in
                                                                            ("no weights" =>
                                                                                 SimpleVariance(),
                                                                             "weights" =>
                                                                                 wv,
                                                                             "a covariance" =>
                                                                                 Covariance()),
                                                                            ce in (family(;
                                                                                          ve = ve)...,
                                                                                   GerberCovariance(;
                                                                                                    ve = ve,
                                                                                                    stat = Gerber0()),
                                                                                   GerberCovariance(;
                                                                                                    ve = ve,
                                                                                                    stat = Gerber2()),
                                                                                   GerberCovariance(;
                                                                                                    ve = ve,
                                                                                                    t = 0.0,
                                                                                                    pdm = nothing),
                                                                                   SmythBrobyCovariance(;
                                                                                                        ve = ve,
                                                                                                        stat = SmythBrobyCount2()))

        R, sd = cor(ce, Xc), vec(std(ve, Xc))
        @test iszero(sd[5]) && unit_row(R)
        # The other rows are the correlation times the deviations of `ve`, bit for bit.
        S = cov(ce, Xc)
        @test zero_row(S) && S == cor2cov(R, sd)
        St = cov(ce, permutedims(Xc); dims = 2)
        @test zero_row(St) && isapprox(St, S; rtol = 1e-12)
        @test iszero(var(ce, Xc)[5]) && iszero(std(ce, Xc)[5])
    end
    @testset "The other ways to call $(nameof(typeof(ce)))" for ce in family()
        S = cov(ce, Xc)
        st = CCM.update_online_estimator(Online(ce))
        for rows in (1:100, 101:T)
            st = partial_fit!(st, Xc[rows, :])
        end
        @test isapprox(cov(st), S; rtol = 1e-12) && zero_row(cov(st))
        @test cov(ce, Xc,
                  AssetPanel(; pf = [NumericPanelField(; name = "m", vals = ones(N + 1))])) ==
              S
        # An asset with a gap leaves the panel fit, and the constant keeps its zero.
        Xg = copy(Xc)
        Xg[15, 2] = NaN
        on = trues(T, N + 1)
        pnl = AssetPanel(; pf = [NumericPanelField(; name = "m", vals = ones(T, N + 1))],
                         amsk = on, emsk = on)
        Sg = cov(ce, Xg, pnl)
        @test all(isnan, Sg[2, :]) && iszero(Sg[5, [1; 3:(N + 1)]])
        @test zero_row(cov(WindowedCovariance(; ce = ce, window = 60), Xc))
        @test iszero(CCM.variance_series(ce, Xc[1:12, :])[12, 5])
        @test zero_row(cov(PortfolioOptimisersCovariance(; ce = ce), Xc))
    end
    @testset "Float32, $(nameof(typeof(ce)))" for ce in (family()...,
                                                         GerberCovariance(; stat = Gerber0()))
        X32, Xc32 = Float32.(X), Float32.(Xc)
        @test zero_row(cov(ce, Xc32))
        # The zero of a pair with no crossing has the type of the other entries.
        @test eltype(cor(ce, Xc32)) == eltype(cor(ce, X32))
        @test isconcretetype(eltype(cor(ce, Xc32)))
    end
    @testset "The floor of the thresholds" begin
        sd = std(SimpleVariance(), X)
        @test CCM.threshold_deviation(sd) === sd
        sc = std(SimpleVariance(), Xc)
        lo = CCM.threshold_deviation(sc)
        @test lo[5] == eps() && lo[1, keep] == sc[1, keep] && iszero(sc[5])
    end
    @testset "A cash account whose returns differ by round-off" begin
        p = 100 .* cumprod(fill(1.0001, T + 1))
        Xr = copy(Xc)
        Xr[:, 5] .= p[2:end] ./ p[1:T] .- 1
        v = var(SimpleVariance(), Xr)[5]
        # The variance is not zero, and it is below the bound of a graphical lasso.
        @test v > 0 && CCM.is_zero_variance(v)
        for ce in family()
            @test cov(ce, Xr)[5, 5] ≈ v
        end
    end
    stored = StoredDeviation(vec(std(SimpleVariance(), Xc)))
    @testset "The estimator keeps its array, $(nameof(typeof(ce)))" for ce in family(;
                                                                                     ve = stored)
        sd, S = copy(ce.ve.sd), cov(ce, Xc)
        @test zero_row(S)
        # A second call reads the same deviations, so neither method can write into them.
        R = cor(ce, Xc)
        @test ce.ve.sd == sd && cov(ce, Xc) == S == cor2cov(R, sd)
    end
    # These steps read the whole matrix, so a constant with a small variance moved the other
    # assets. The default decay of `GerberIQCovariance` reads the number of assets, so its other assets
    # move with the constant in every case, and the test leaves it out.
    @testset "Matrix processing leaves the asset out, $(nameof(typeof(ce)))" for ce in
                                                                                 (GerberCovariance(),
                                                                                  SmythBrobyCovariance())
        for mp in (MatrixProcessing(; dn = Denoise(; noise = FixedDenoise())),
                   MatrixProcessing(; dn = NonlinearShrinkage()),
                   MatrixProcessing(; custom = LoGo()))
            pc = PortfolioOptimisersCovariance(; ce = ce, mp = mp)
            D = cov(pc, Xc)
            @test zero_row(D)
            @test isapprox(D[keep, keep], cov(pc, X); rtol = 1e-10)
        end
    end
    @testset "The distance of $(nameof(typeof(ce)))" for ce in family()
        # The estimator defines the correlation of a constant, so the distance reader keeps the
        # asset. A covariance matrix alone does not, so its distances have no value there.
        D = distance(Distance(), ce, Xc)
        @test iszero(D[5, 5]) && all(≈(sqrt(0.5)), D[5, keep])
        @test all(isnan, distance(Distance(), cov(ce, Xc))[5, :])
    end
    @testset "A correlation view on a constant is refused" begin
        nx = ["A$i" for i in 1:(N + 1)]
        rd = ReturnsResult(; nx = nx, X = Xc)
        sets = UniverseSets(; dict = Dict("nx" => nx))
        # The second view reads the prior correlation of the constant, which is `NaN`.
        views = ("(A1, A5) == 0.3" => DomainError,
                 "(A1, A2) == prior(A1, A5)" => ArgumentError)
        for ce in family()
            pe = EmpiricalPrior(; ce = PortfolioOptimisersCovariance(; ce = ce))
            for (val, err) in views
                epp = EntropyPoolingPrior(; pe = pe, sets = sets,
                                          rho_views = LinearConstraintEstimator(;
                                                                                val = val))
                @test_throws err prior(epp, rd)
            end
        end
    end
end

@testset "A reader of the covariance answers for a constant asset (#2869)" begin
    (; F, X, Xc, w, c, T, N, keep) = constant_fixture()
    pr = prior(EmpiricalPrior(), Xc)
    @testset "The mask of the positive variances" begin
        @test isnothing(CCM.positive_variance_mask(cov(X)))
        @test CCM.positive_variance_mask(pr.sigma) == [i != 5 for i in 1:(N + 1)]
        @test CCM.positive_variance_mask(Diagonal([1.0, 0.0])) == [true, false]
        D = CCM.principal_block(Diagonal([1.0, 0.0, 2.0]), [1, 3])
        @test D isa Diagonal && D == Diagonal([1.0, 2.0])
    end
    # The answer at a zero variance is the limit of the answers as the variance goes to zero.
    near(v) = (S = copy(pr.sigma); S[5, 5] = v; S)
    @testset "The shrunk expected returns, $(nameof(typeof(tgt)))" for tgt in (GrandMean(),
                                                                               VolatilityWeighted(),
                                                                               MeanSquaredError())
        for alg in (JamesStein(; target = tgt), BayesStein(; target = tgt),
                    BodnarOkhrinParolya(; target = tgt))
            est(S) = vec(mean(ShrunkExpectedReturns(; ce = ConstantColumnMatrix(S),
                                                    shr = alg), Xc))
            @test isapprox(est(pr.sigma), est(near(1e-22)); rtol = 1e-6)
            @test all(isfinite, vec(mean(ShrunkExpectedReturns(; shr = alg), Xc)))
        end
    end
    @testset "Two constants share the weight of the volatility-weighted target" begin
        Xt = hcat(Xc, fill(3 * c, T))
        mu = mean(SimpleExpectedReturns(), Xt)
        S = cov(Covariance(), Xt)
        @test CCM.target_mean(VolatilityWeighted(), mu, S)[1] ≈ (mu[5] + mu[end]) / 2
        # The two are not equal to the target, so the intensity has the limit zero.
        for alg in (BayesStein(; target = VolatilityWeighted()), BodnarOkhrinParolya())
            @test vec(mean(ShrunkExpectedReturns(; shr = alg), Xt)) == vec(mu)
        end
        # A sample of constants alone gives the sample mean.
        R = repeat([0.01 0.02 0.03], 40)
        for alg in (JamesStein(), BayesStein(), BodnarOkhrinParolya())
            @test mean(ShrunkExpectedReturns(; shr = alg), R) == R[1:1, :]
        end
    end
    @testset "A window of equal constants gives the sample mean (#3155), $(nameof(typeof(tgt)))" for tgt in
                                                                                                     (GrandMean(),
                                                                                                      VolatilityWeighted(),
                                                                                                      MeanSquaredError())
        me = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya(; target = tgt))
        # More rows than assets, as many, fewer, and one asset.
        for (t, n) in ((T, 3), (12, 12), (8, 12), (T, 1)), v in (c, 0.0, -c)
            R = fill(v, t, n)
            @test mean(me, R) == fill(v, 1, n)
            @test mean(me, permutedims(R); dims = 2) == fill(v, n, 1)
        end
        # The type and the shape are those of the estimate of a window that varies.
        c32, X32 = Float32(c), Float32.(X)
        for R in (fill(c32, T, 3), X32)
            @test @inferred(mean(me, R)) isa Matrix{Float32}
        end
        @test mean(me, fill(c32, T, 3)) == fill(c32, 1, 3)
        # It is the limit of a sample whose variance goes to zero. The distance from the
        # constant falls with the deviation of the returns, and not with the variance.
        dist(d) = maximum(abs, mean(me, c .+ d .* X[:, 1:3]) .- c)
        @test isapprox(dist(1e-2) / dist(1e-4), 100; rtol = 1e-6)
        # One row has no more observations than the one counted asset, so the row check comes
        # first, as it does in the prior.
        one_row = ShrunkExpectedReturns(; shr = me.shr,
                                        ce = ConstantColumnMatrix(zeros(3, 3)))
        @test_throws "got T = 1, N = 1" mean(one_row, fill(c, 1, 3))
        # Equal means of assets that move have no limit, and the error stays. The column sums
        # of these dyadic values are exact.
        v = ((1:40) .- 41 / 2) ./ 512 .+ 1 / 4
        for W in (reduce(hcat, (circshift(v, k) for k in (0, 7, 19))), reshape(v, :, 1))
            @test_throws DomainError mean(me, W)
        end
    end
    @testset "The constant assets count as one (#3133), $(nameof(typeof(alg)))" for alg in
                                                                                    (BayesStein(;
                                                                                                target = VolatilityWeighted()),
                                                                                     BodnarOkhrinParolya())
        est(k, rows = 1:T) = vec(mean(ShrunkExpectedReturns(; shr = alg),
                                      hcat(X, fill(c, T, k))[rows, :]))
        one_cash = est(1)
        @test one_cash[1:N] != vec(mean(X; dims = 1))
        for k in (2, 10)
            @test isapprox(est(k)[1:N], one_cash[1:N]; rtol = 1e-12)
            @test all(isapprox(one_cash[end]; rtol = 1e-12), est(k)[(N + 1):end])
        end
        # A window with fewer rows than assets, and with more rows than counted assets.
        @test isapprox(est(10, 1:20)[1:N], est(1, 1:20)[1:N]; rtol = 1e-10)
    end
    @testset "The count of the constant assets" begin
        @test CCM.shrinkage_asset_count(nothing, 4) == 4
        @test CCM.shrinkage_asset_count(BitVector([1, 0, 1, 1]), 4) == 4
        @test CCM.shrinkage_asset_count(BitVector([1, 0, 0, 0]), 4) == 2
        me = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya())
        Xt = hcat(X, fill(c, T, 10))
        # The row check of the prior counts as the mean does.
        @test isnothing(CCM.fit_rows_message(me, Xt[1:20, :]))
        cause = "got T = $(N + 1), N = $(N + 1)"
        @test endswith(CCM.fit_rows_message(me, Xt[1:(N + 1), :]), cause)
        @test_throws cause mean(me, Xt[1:(N + 1), :])
        # An asset that the mask leaves out is no constant of the fit.
        amsk = trues(20, N + 10)
        amsk[:, (N + 2):end] .= false
        @test isnothing(CCM.fit_rows_message(me, Xt[1:20, :]; amsk = amsk))
        amsk[:, 1:4] .= false
        @test endswith(CCM.fit_rows_message(me, Xt[1:9, :]; amsk = amsk[1:9, :]),
                       "got T = 9, N = 9")
    end
    @testset "The row check reads the covariance of the mean (#3133)" begin
        # The batch prior, and the prior that the online step carries.
        both(pe, R) = (prior(pe, R),
                       prior(partial_fit!(partial_fit!(pe, R[1:5, :]), R[6:end, :])))
        Xt = hcat(X, fill(c, T, 10))
        # A shrinkage covariance gives a constant asset a positive variance, so each one
        # counts, and 20 rows are too few for the 22 assets.
        ce = Covariance(;
                        ce = GeneralCovariance(;
                                               ce = LinearShrinkage(DiagonalCommonVariance(),
                                                                    :lw)))
        me = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya(), ce = ce)
        @test_throws "got T = 20, N = 22" mean(me, Xt[1:20, :])
        prs = @test_logs((:warn, r"got T = 20, N = 22"), match_mode = :any,
                         both(EmpiricalPrior(; me = me), Xt[1:20, :]))
        @test all(CCM.prices_no_asset, prs)
        # Halted assets alone with one return count as one. Their estimate is the return, with
        # fewer rows than assets, as many, and more (#3155).
        halted = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya())
        for t in (8, 12, 20)
            R = fill(c, t, 12)
            @test isnothing(CCM.fit_rows_message(halted, R))
            for pr1 in both(EmpiricalPrior(; me = halted), R)
                @test pr1.mu == fill(c, 12)
                @test iszero(pr1.sigma)
            end
            # An asset that the mask leaves out does not move the count of the others.
            amsk = trues(t, 12)
            amsk[:, end] .= false
            @test isnothing(CCM.fit_rows_message(halted, hcat(R[:, 1:11], X[1:t, 1]);
                                                 amsk = amsk))
        end
        # The check does not fit a covariance with a row limit of its own, and it does not
        # raise the cause of a fit that cannot read the values. Each constant then counts.
        # The row check of a window past the rows of the sample raises a `BoundsError`.
        wce = WindowedCovariance(; window = 1:15)
        @test endswith(CCM.fit_rows_message(ShrunkExpectedReturns(;
                                                                  shr = BodnarOkhrinParolya(),
                                                                  ce = wce), Xt[1:8, :]),
                       "got T = 8, N = 22")
        for ce in (MinimumCovarianceDeterminant(), SingularColumnCovariance(),
                   DomainColumnCovariance())
            est = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya(), ce = ce)
            @test endswith(CCM.fit_rows_message(est, Xt[1:20, :]), "got T = 20, N = 22")
        end
        # The check raises an interrupt again.
        stop = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya(),
                                     ce = InterruptedColumnCovariance())
        @test_throws InterruptException CCM.fit_rows_message(stop, Xt[1:20, :])
        # The default covariance gives them a zero variance, so they count as one.
        for pr1 in both(EmpiricalPrior(; me = halted), Xt[1:20, :])
            @test all(isfinite, pr1.mu)
            @test isapprox(pr1.mu, vec(mean(halted, Xt[1:20, :])); rtol = 1e-10)
        end
    end
    @testset "The row check fits only for two constant assets (#3133)" begin
        fits = Ref(0)
        me = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya(),
                                   ce = CountedColumnCovariance(fits))
        # No constant asset, and one, in a window with no more rows than assets.
        for W in (X[1:8, :], hcat(X, fill(c, T))[1:8, :])
            @test !isnothing(CCM.fit_rows_message(me, W))
        end
        # Two constant columns, of which the mask leaves one out.
        Xt = hcat(X, fill(c, T, 2))[1:8, :]
        amsk = trues(size(Xt))
        amsk[:, end] .= false
        @test !isnothing(CCM.fit_rows_message(me, Xt; amsk = amsk))
        @test fits[] == 0
        @test isnothing(CCM.fit_rows_message(me, hcat(X, fill(c, T, 10))[1:20, :]))
        @test fits[] == 1
    end
    @testset "The row check reads no implied volatility (#3133)" begin
        iv = 0.2 .+ abs.(hcat(X, X[:, 1:10])[1:20, :])
        ce = ImpliedVolatility(; predictor = ImpliedVolatilityPremium(), ppy = 252)
        me = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya(), ce = ce)
        pe = EmpiricalPrior(; me = me)
        for W in (X[1:8, :], hcat(X, fill(c, T, 10))[1:20, :])
            N1 = size(W, 2)
            rd = ReturnsResult(; nx = string.(1:N1), X = W, iv = iv[axes(W, 1), 1:N1],
                               ivpa = 1.2)
            rows(r) = CCM.port_opt_view(rd, r, :)
            online() = prior(partial_fit!(partial_fit!(pe, rows(1:5)), rows(6:size(W, 1))))
            cause = "got T = $(size(W, 1)), N = $N1"
            for fit in (() -> prior(pe, rd), online)
                pr1 = @test_logs((:warn, Regex(cause)), match_mode = :any, fit())
                @test CCM.prices_no_asset(pr1)
            end
        end
    end
    @testset "A graph reader counts in the frame that it reads (#3133)" begin
        W = hcat(X, fill(c, T, 10))[1:20, :]
        nx = string.(1:size(W, 2))
        rd = ReturnsResult(; nx = nx, X = W, nb = ["b"],
                           B = 0.01 .* randn(StableRNG(5), 20))
        me = ShrunkExpectedReturns(; shr = BodnarOkhrinParolya())
        cle = ClustersEstimator(;
                                ce = PortfolioOptimisersCovariance(;
                                                                   ce = Covariance(;
                                                                                   me = me)),
                                x_src = ExcessSource())
        pr1 = prior(EmpiricalPrior(), rd)
        ser = HierarchicalSeriation(; cle = cle)
        @test occursin("got T = 20, N = 22",
                       CCM.graph_reader_rows_message(ser, nothing, pr1, rd))
        msk = trues(22)
        msk[1] = false
        @test occursin("got T = 20, N = 21",
                       CCM.graph_reader_rows_message(ser, msk, pr1, rd))
        opt = HierarchicalRiskParity(; ser = ser, fb = EqualWeighted())
        res = optimise(opt, rd)
        @test isa(res.fb[1][2].retcode, OptimisationFailure)
        @test occursin("got T = 20, N = 22", res.fb[1][2].retcode.res)
        @test res.w ≈ fill(1 / 22, 22)
    end
    @testset "LoGo builds its graph on the other assets" begin
        ce = PortfolioOptimisersCovariance(; mp = MatrixProcessing(; custom = LoGo()))
        S = cov(ce, Xc)
        @test iszero(S[5, :]) && iszero(S[:, 5])
        @test isapprox(S[keep, keep], cov(ce, X); rtol = 1e-10)
        # A distance that reads the sample reads the columns of the other assets.
        for dims in (1, 2)
            je = LoGo(; de = Distance(; transform = VariationOfInformationDistance()))
            S1, S2 = copy(pr.sigma), pr.sigma[keep, keep]
            CCM.logo!(je, S1, dims == 1 ? Xc : permutedims(Xc); dims = dims)
            CCM.logo!(je, S2, dims == 1 ? X : permutedims(X); dims = dims)
            @test S1[keep, keep] == S2 && iszero(S1[5, :])
        end
        Z = zeros(3, 3)
        CCM.logo!(LoGo(), Z)
        @test iszero(Z)
    end
    @testset "Geodesic shrinkage keeps the zero row" begin
        @test iszero(CCM.geodesic_point(DiagonalTarget(), zeros(2, 2), 0.3))
        for tgt in (IdentityTarget(), ScaledIdentityTarget(), DiagonalTarget(),
                    CommonCovarianceTarget(), ConstantCorrelationTarget(),
                    Matrix(1e-4 * I, N + 1, N + 1))
            ce = GeodesicShrinkageCovariance(; target = tgt, alpha = 0.3)
            S = cov(ce, Xc)
            @test iszero(S[5, :]) && iszero(S[:, 5])
            @test isposdef(S[keep, keep])
            @test all(isnan, cor(ce, Xc)[5, :])
        end
        for tgt in (DiagonalTarget(), ConstantCorrelationTarget()), alpha in (0.3, 1.0)
            ce = GeodesicShrinkageCovariance(; target = tgt, alpha = alpha)
            @test isapprox(cov(ce, Xc)[keep, keep], cov(ce, X); rtol = 1e-10)
        end
    end
    @testset "RadialTailDecay reads the distances of the other assets" begin
        rule = RadialTailDecay(; min_k = 5)
        prk = prior(EmpiricalPrior(), X)
        kappa(p, s) = rule(:kappa, p, nothing, nothing,
                           CalibrationContext(; alpha = 0.1, series = s))
        for s in (ReturnsSeries(), AbsoluteDrawdownSeries(), RelativeDrawdownSeries())
            @test isapprox(kappa(pr, s), kappa(prk, s); rtol = 1e-8)
        end
        # The factor of the prior has a zero column for the constant.
        Fk = zeros(N, N + 1)
        Fk[:, keep] = cholesky(prk.sigma).U
        prf = LowOrderPrior(; X = Xc, mu = pr.mu, sigma = pr.sigma, chol = Fk)
        @test isapprox(kappa(prf, ReturnsSeries()), kappa(prk, ReturnsSeries());
                       rtol = 1e-8)
        # Constants alone have no distance.
        p0 = prior(EmpiricalPrior(), repeat([0.01 0.02 0.03], T))
        @test_throws CCM.SingularFitError kappa(p0, ReturnsSeries())
    end
    @testset "The Normal uncertainty sets" begin
        rd = ReturnsResult(; nx = string.(1:(N + 1)), X = Xc)
        rdk = ReturnsResult(; nx = string.(keep), X = X)
        ue(alg) = NormalUncertaintySet(; pe = EmpiricalPrior(), shape = alg, n_sim = 200,
                                       rng = StableRNG(1), seed = 7)
        s, sk = sigma_ucs(ue(BoxUncertaintySetAlgorithm()), rd),
                sigma_ucs(ue(BoxUncertaintySetAlgorithm()), rdk)
        for f in (:lb, :ub)
            B = getproperty(s, f)
            @test iszero(B[5, :]) && iszero(B[:, 5])
            @test isapprox(B[keep, keep], getproperty(sk, f); rtol = 1e-8)
        end
        for diagonal in (true, false)
            alg = EllipsoidalUncertaintySetAlgorithm(;
                                                     radius = NormalKUncertaintyAlgorithm(),
                                                     diagonal = diagonal)
            # The constant adds nothing to a distance, so the radius is the one without it.
            m, mk = mu_ucs(ue(alg), rd), mu_ucs(ue(alg), rdk)
            @test iszero(m.sigma[5, :])
            @test isapprox(m.k, mk.k; rtol = 1e-8)
        end
        alg = EllipsoidalUncertaintySetAlgorithm(; radius = NormalKUncertaintyAlgorithm())
        v, vk = sigma_ucs(ue(alg), rd), sigma_ucs(ue(alg), rdk)
        @test isapprox(v.k, vk.k; rtol = 1e-8)
        # A sample of constants alone has no error to draw.
        Z = zeros(3, 3)
        u0 = ue(BoxUncertaintySetAlgorithm())
        @test all(iszero, CCM.sigma_normal_box_bounds(u0, Float64, 10, Z, 0.05))
        @test iszero(CCM.normal_mu_error_sample(u0, StableRNG(1), ones(3), Z))
        @test iszero(CCM.normal_sigma_error_sample(u0, StableRNG(1), Z, Z, 10, 3))
    end
    @testset "Bayesian Black-Litterman with a constant factor" begin
        cf = c
        Fc = hcat(F[:, 1], fill(cf, T), F[:, 3])
        nf = ["f1", "f2", "f3"]
        bbl(F, nf, v) = prior(BayesianBlackLittermanPrior(;
                                                          pe = FactorPrior(;
                                                                           pe = EmpiricalPrior()),
                                                          sets = UniverseSets(;
                                                                              tfkey = "nf",
                                                                              dict = Dict("nx" =>
                                                                                              string.(1:N),
                                                                                          "nf" =>
                                                                                              nf)),
                                                          views = LinearConstraintEstimator(;
                                                                                            val = [v])),
                              ReturnsResult(; nx = string.(1:N), X = X, nf = nf, F = F))
        p = bbl(Fc, nf, "f1 == 0.002")
        pk = bbl(Fc[:, [1, 3]], nf[[1, 3]], "f1 == 0.002")
        @test isapprox(p.mu, pk.mu; rtol = 1e-8)
        @test isapprox(p.sigma, pk.sigma; rtol = 1e-8)
        @test p.f_pr.mu[2] === cf
        @test iszero(p.f_pr.sigma[2, :])
        # A view that adds the constant to a factor states the value of the factor.
        q = bbl(Fc, nf, "f1 + f2 == $(0.002 + cf)")
        @test isapprox(q.mu, p.mu; rtol = 1e-8)
        # The intercept of the assets takes the part of the constant factor.
        z = CCM.moving_factor_view(BitVector([1, 0]), [1.0, 2.0], [3.0 0.0; 0.0 0.0],
                                   [1.0 1.0], [5.0], [1.0 4.0], [0.5])
        @test z == ([1.0], [3.0;;], [1.0;;], [3.0], [1.0;;], [8.5])
    end
    @testset "The bins of a pair" begin
        for wi in (nothing, w)
            for (a, b) in ((Xc[:, 5], X[:, 1]), (X[:, 1], Xc[:, 5]))
                @test CCM.calc_num_bins(HacineGharbiRavier(), a, b, 5, 1, T, wi) == 1
            end
            @test CCM.calc_num_bins(HacineGharbiRavier(), X[:, 1], X[:, 2], 1, 2, T, wi) > 1
            # Each variance rounds to zero, so the correlation is 0 / 0, and one bin holds the
            # pair although neither column is constant.
            @test CCM.calc_num_bins(HacineGharbiRavier(), 1e-200 * X[:, 1],
                                    1e-200 * X[:, 2], 1, 2, T, wi) == 1
        end
    end
end

@testset "The other samples centred on their own mean (#2869)" begin
    (; X, Xc, w, c, T, N, keep) = constant_fixture()
    x = fill(c, T)
    @testset "Vector measures" begin
        for wi in (nothing, w)
            @test CCM.vector_to_scalar_measure(MeanValue(; w = wi), x) === c
            @test iszero(CCM.vector_to_scalar_measure(StandardDeviationValue(; w = wi), x))
            @test iszero(CCM.vector_to_scalar_measure(VarianceValue(; w = wi), x))
            # A centre of the caller stays.
            @test CCM.vector_to_scalar_measure(VarianceValue(; w = wi), x; mean = 0.0) > 0
            @test CCM.vector_to_scalar_measure(StandardDeviationValue(; w = wi), x;
                                               mean = 0.0) > 0
            @test CCM.vector_to_scalar_measure(StandardisedValue(; mv = MeanValue(; w = wi),
                                                                 sv = StandardDeviationValue(;
                                                                                             w = wi)),
                                               x) == c / sqrt(eps())
        end
        @test CCM.vector_to_scalar_measure(StandardDeviationValue(), X[:, 1]) ===
              std(X[:, 1])
        @test CCM.vector_to_scalar_measure(VarianceValue(), X[:, 1]) === var(X[:, 1])
        @test CCM.vector_to_scalar_measure(VarianceValue(; w = w), X[:, 1]) ===
              var(X[:, 1], w; corrected = true)
        t = Tuple(X[1:5, 1])
        @test CCM.vector_to_scalar_measure(StandardDeviationValue(), t) === std(t)
        @test CCM.vector_to_scalar_measure(VarianceValue(), t) === var(t)
        @test CCM.vector_to_scalar_measure(MeanValue(), t) === mean(t)
    end
    @testset "Risk measures of a constant series" begin
        for wi in (nothing, w)
            for r in (LowOrderMoment(; w = wi, moment = MeanAbsoluteDeviation()),
                      LowOrderMoment(; w = wi),
                      LowOrderMoment(; w = wi, moment = SecondMoment()),
                      HighOrderMoment(; w = wi), ThirdCentralMoment(; w = wi),
                      MedianAbsoluteDeviation(; w = wi, mu = MeanCentring()))
                @test iszero(r(x))
            end
            @test MeanReturn(; w = wi)(x) === c
        end
    end
    @testset "Rank-one covariance of a constant window" begin
        @test iszero(cov(RankOneCovariance(), repeat([c 2 * c 3 * c], T)))
    end
    @testset "Uncertainty set factors" begin
        E = hcat(X[:, 1:2], x)
        for L in (CCM.norm_ball_deviation_factor(true, E),
                  CCM.norm_ball_deviation_factor(false, E))
            @test iszero(L[3, :])
        end
    end
    @testset "Forecast moments" begin
        m = CCM.forecast_pooled_moments(x)
        @test m.mean === c && iszero(m.std)
        Xn = copy(Xc)
        Xn[1, 5] = NaN
        cn = rounding_constant(T - 1)
        Xn[2:end, 5] .= cn
        @test CCM.finite_column_mean(Xn)[5] === cn
        for wi in (nothing, w)
            @test CCM.forecast_location(Covariance(; w = wi), Xc)[5] === c
        end
    end
    @testset "Realised attribution" begin
        yc = X[:, 1] .- mean(X[:, 1])
        @test iszero(CCM.attribution_cov(x, yc))
        @test iszero(CCM.attribution_weight_moments(hcat(x, x), 1, T).weight_std)
        # The spread of a family whose exposure does not move.
        @test CCM.attribution_family_spread(["a", "a"], hcat(x, -x ./ 2)) == [0.0]
    end
    @testset "Online selection" begin
        rho, = CCM.lagged_window_correlation(Xc[1:125, :], Xc[126:250, :])
        @test iszero(rho[5, :]) && iszero(rho[:, 5])
        # A constant window has no correlation, so it reaches no positive threshold.
        sel = CorrelationMatch(; window = 5, rho = 0.1)
        ramp, flat = collect(1.0:5.0), fill(rounding_constant(5), 5)
        @test CCM.matched_rows(sel, zeros(0, 0), [flat, ramp], ramp) == [2]
        @test isempty(CCM.matched_rows(sel, zeros(0, 0), [flat, ramp], flat))
    end
end

@testset "The correlation of an estimator of another package marks a variance of zero" begin
    # `StatsBase` gives the constant asset a one on the diagonal and `NaN` beside it.
    S = [4.0 1.0 0.0; 1.0 9.0 0.0; 0.0 0.0 0.0] .* 1e-4
    X = randn(StableRNG(3289), 20, 3)
    rho = cor(GeneralCovariance(; ce = ForeignCovariance(S)), X)
    @test all(isnan, rho[3, :]) && all(isnan, rho[:, 3])
    @test rho[1:2, 1:2] ≈ [1 1/6; 1/6 1]
    # With no constant asset the matrix stays as the estimator gives it.
    P = S + Diagonal([0, 0, 1e-4])
    @test cor(GeneralCovariance(; ce = ForeignCovariance(P)), X) ==
          cor(ForeignCovariance(P), X)
end
