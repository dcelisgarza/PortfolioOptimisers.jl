#=
The location that a covariance forecast is about, for the estimators that centre on something other
than the sample mean and that hold no covariance estimator.

`covariance_forecast_evaluation` centres the test rows on `forecast_location`, which must be the
centre that the estimator used. Issue #3187: a robust estimator had no method there, so its forecast
was scored about the sample mean of the window, which the outliers move and its scatter does not
read. The estimators that take the variances from a `ve` field had the same fault, for a `ve` that
does not centre on the sample mean. `test_08z_covariance_wrapper_gaps.jl` holds the estimators that
wrap another covariance estimator.

The expected values are the fit itself, plain formulas, and the per-step kernel, which takes its
location as an argument and calls no `forecast_location`.
=#
using Test, PortfolioOptimisers, Statistics, LinearAlgebra, StableRNGs, StatsBase
const FL = PortfolioOptimisers

const FL_T, FL_N = 200, 3
# Clean rows with a mean of 0.001, and 5 % of outliers at +0.30 in the training window.
const FL_X = let X = 0.01 .* randn(StableRNG(3187), FL_T + 20, FL_N) .+ 0.001
    X[1:10, :] .+= 0.30
    X
end
const FL_TRAIN, FL_TEST = FL_X[1:FL_T, :], FL_X[(FL_T + 1):end, :]
const FL_RD = ReturnsResult(; nx = ["a", "b", "c"], X = FL_X)
const FL_CV = IndexWalkForward(FL_T, 20)
const FL_ROBUST = (MinimumCovarianceDeterminant(), TylerCovariance(), SCovariance(),
                   MMCovariance())
column_means(X) = vec(sum(X; dims = 1)) ./ size(X, 1)
fl_same(a, b) = isapprox(a, b; rtol = 1e-10, nans = true)

# An estimator of a user, which states no location.
struct UserCovariance <: FL.AbstractCovarianceEstimator end
function Statistics.cov(::UserCovariance, X::FL.MatNum; dims::Int = 1, kwargs...)
    return cov(X; dims = dims)
end
# A robust estimator of a user, which counts its fits. Its location is the column medians.
struct CountedRobust <: FL.AbstractRobustCovarianceEstimator
    fits::Base.RefValue{Int}
end
function StatsBase.fit(ce::CountedRobust, X::FL.MatNum; dims::Int = 1, mean = nothing,
                       kwargs...)
    ce.fits[] += 1
    X = isone(dims) ? X : permutedims(X)
    n = size(X, 1)
    mu = vec(median(X; dims = 1))
    return FL.RobustCovarianceResult(; mu = mu, sigma = (X .- mu')' * (X .- mu') ./ n,
                                     d2 = ones(n), w = ones(n), outlier = falses(n),
                                     intensity = nothing)
end

@testset "A robust estimator answers the location of its fit (#3187)" begin
    for ce in FL_ROBUST
        c = FL.forecast_location(ce, FL_TRAIN)
        fit = StatsBase.fit(ce, FL_TRAIN)
        @test c == fit.mu
        # The outliers move the sample mean by 0.015 and not the location of the fit.
        @test all(x -> abs(x - 0.001) < 0.004, c)
        @test all(>(0.012), column_means(FL_TRAIN))
        @test fl_same(FL.forecast_location(ce, permutedims(FL_TRAIN); dims = 2), c)
        # The evaluation gives the score of the kernel at that location.
        res = covariance_forecast_evaluation(ce, FL_RD, FL_CV)
        ref = FL.covariance_forecast_step(fit.sigma, FL_TEST, fit.mu, nothing,
                                          FL.RealisedCovariance())
        @test only(res.mahalanobis_ratio) ≈ ref.mahalanobis_ratio
        @test only(res.qlike) ≈ ref.qlike
        # The score at the sample mean blames a right matrix.
        old = FL.covariance_forecast_step(fit.sigma, FL_TEST, column_means(FL_TRAIN),
                                          nothing, FL.RealisedCovariance())
        @test res.mahalanobis_ratio[1] < old.mahalanobis_ratio
        @test res.qlike[1] < old.qlike
    end
end

@testset "A robust location over a panel, a buffer, a wrapper and a prior (#3187)" begin
    ce = MinimumCovarianceDeterminant()
    mu = StatsBase.fit(ce, FL_TRAIN).mu
    # An asset outside the Coverage Universe has no location, and the others have that of their
    # own fit.
    Z = copy(FL_TRAIN)
    Z[5, 2] = NaN
    pnl = AssetPanel(; amsk = trues(FL_T, FL_N), emsk = trues(FL_T, FL_N))
    c = FL.forecast_location(ce, Z, pnl)
    @test isnan(c[2]) && c[[1, 3]] == StatsBase.fit(ce, FL_TRAIN[:, [1, 3]]).mu
    sigma, cs = FL.covariance_and_location(ce, Z, pnl)
    @test isequal(cs, c) && isequal(sigma, cov(ce, Z, pnl))
    # The transposed sample gives the same two moments.
    st, ct = FL.covariance_and_location(ce, permutedims(Z), pnl; dims = 2)
    @test fl_same(st, sigma) && fl_same(ct, c)
    # The buffer of an online estimator gives the batch location over its rows.
    on = partial_fit!(FL.Online(ce; max_history = FL_T), FL_TRAIN)
    @test fl_same(FL.forecast_location(on), mu)
    batch = covariance_forecast_evaluation(ce, FL_RD, FL_CV)
    online = covariance_forecast_evaluation(FL.Online(ce; max_history = FL_T), FL_RD,
                                            OnlineIndexWalkForward(FL_T, 20))
    @test online.mahalanobis_ratio ≈ batch.mahalanobis_ratio
    # A wrapper forwards, and a graphical lasso reads the centre of its `ce`.
    for wrapper in
        (PortfolioOptimisersCovariance(; ce = ce), GeodesicShrinkageCovariance(; ce = ce),
         GraphicalLassoCovariance(; ce = ce), WindowedCovariance(; ce = ce))
        @test FL.forecast_location(wrapper, FL_TRAIN) == mu
    end
    pre = GraphicalLassoCovariance(; ce = ExpWeightedCovariance(; centring = PreCentred()))
    @test iszero(FL.forecast_location(pre, FL_TRAIN))
    # A prior reads the location of its `ce`, also when it publishes another mean.
    rdt = FL.port_opt_view(FL_RD, 1:FL_T, :)
    @test FL.forecast_location(EmpiricalPrior(; ce = ce), rdt) == mu
    @test prior(EmpiricalPrior(; ce = ce), rdt).mu ≈ column_means(FL_TRAIN)
end

@testset "An evaluation fits a robust estimator once per step (#3187)" begin
    ce = CountedRobust(Ref(0))
    res = covariance_forecast_evaluation(ce, FL_RD, FL_CV)
    @test ce.fits[] == 1
    mu = vec(median(FL_TRAIN; dims = 1))
    S = (FL_TRAIN .- mu')' * (FL_TRAIN .- mu') ./ FL_T
    ref = FL.covariance_forecast_step(S, FL_TEST, mu, nothing, FL.RealisedCovariance())
    @test only(res.mahalanobis_ratio) ≈ ref.mahalanobis_ratio
end

@testset "A variance estimator answers its own centre (#3187)" begin
    X = FL_TRAIN
    w = pweights(range(0.5, 1.5; length = FL_T))
    weighted(Z, u) = [sum(u .* Z[:, j]) / sum(u) for j in axes(Z, 2)]
    lambda = 0.94 .^ ((FL_T - 1):-1:0)
    # The last 30 rows alone.
    tail_rows = (FL_T - 29):FL_T
    cases = ((SimpleVariance(), column_means(X)),
             (SimpleVariance(; me = nothing), column_means(X)),
             (SimpleVariance(; w = w), weighted(X, w)),
             (SimpleVariance(; cvg = CoveragePolicy()), column_means(X)),
             (SimpleVariance(; w = w, cvg = CoveragePolicy()), weighted(X, w)),
             (ExpWeightedVariance(; decay = 0.94, min_obs = 5), weighted(X, lambda)),
             (ExpWeightedVariance(; min_obs = 5, centring = PreCentred()), zeros(FL_N)),
             (RegimeAdjustedExpWeightedVariance(; decay = 0.94, min_obs = 5),
              weighted(X, lambda)),
             (RegimeAdjustedExpWeightedVariance(; min_obs = 5, centring = PreCentred()),
              zeros(FL_N)),
             (WindowedVariance(; ve = SimpleVariance(), window = 30),
              column_means(X[tail_rows, :])))
    for (ve, c) in cases
        @test isapprox(FL.forecast_location(ve, X), c; rtol = 1e-8)
        @test isapprox(FL.forecast_location(ve, permutedims(X); dims = 2), c; rtol = 1e-8)
    end
    # A given `mean` is the centre, also over a window.
    m = fill(0.002, 1, FL_N)
    for ve in (SimpleVariance(), WindowedVariance(; ve = SimpleVariance(), window = 30))
        @test FL.forecast_location(ve, X; mean = m) == vec(m)
    end
    # Under a policy, each asset has the mean of its own observations.
    Z = copy(X)
    Z[7, 2] = NaN
    keep = setdiff(1:FL_T, 7)
    amsk = trues(FL_T, FL_N)
    amsk[1:12, 3] .= false
    for (ve, u) in ((SimpleVariance(; cvg = CoveragePolicy()), ones(FL_T)),
                    (SimpleVariance(; w = w, cvg = CoveragePolicy()), collect(w)))
        c = FL.forecast_location(ve, Z; active_mask = amsk)
        @test c[2] ≈ only(weighted(X[keep, 2:2], u[keep]))
        @test c[3] ≈ only(weighted(X[13:end, 3:3], u[13:end]))
    end
    # The state of a fold gives the location of the batch.
    for ve in (SimpleVariance(), ExpWeightedVariance(; decay = 0.94, min_obs = 5),
               RegimeAdjustedExpWeightedVariance(; decay = 0.94, min_obs = 5))
        @test fl_same(FL.forecast_location(partial_fit!(ve, X)),
                      FL.forecast_location(ve, X))
        @test_throws ArgumentError FL.forecast_location(ve)
    end
end

@testset "An estimator that scales by the deviations of `ve` answers its centre (#3187)" begin
    X = FL_X[11:120, :]
    ve = ExpWeightedVariance(; min_obs = 5, centring = PreCentred())
    v = vec(var(ve, X))
    for ce in (KendallCovariance(; ve = ve), SpearmanCovariance(; ve = ve),
               GerberCovariance(; ve = ve), SmythBrobyCovariance(; ve = ve),
               GerberIQCovariance(; ve = ve), LowerTailDependenceCovariance(; ve = ve),
               MutualInformationCovariance(; ve = ve))
        # The matrix has the variances of `ve`, which are about zero.
        @test isapprox(diag(cov(ce, X)), v; rtol = 1e-8)
        @test iszero(FL.forecast_location(ce, X))
        @test iszero(FL.forecast_location(ce, X, nothing))
    end
    @test FL.forecast_location(GerberCovariance(), X) ≈ column_means(X)
    # The estimator of the variances can come from another package.
    @test FL.forecast_location(GerberCovariance(; ve = StatsBase.SimpleCovariance()), X) ≈
          column_means(X)
end

@testset "An estimator of a user keeps the sample mean (#3187)" begin
    ce = UserCovariance()
    @test FL.forecast_location(ce, FL_TRAIN) ≈ column_means(FL_TRAIN)
    res = covariance_forecast_evaluation(ce, FL_RD, FL_CV)
    ref = FL.covariance_forecast_step(cov(FL_TRAIN), FL_TEST, column_means(FL_TRAIN),
                                      nothing, FL.RealisedCovariance())
    @test only(res.mahalanobis_ratio) ≈ ref.mahalanobis_ratio
end

@testset "Census: each covariance estimator of the library states its location (#3187)" begin
    fallback = which(FL.forecast_location,
                     Tuple{FL.AbstractCovarianceEstimator, Matrix{Float64}})
    # The estimators whose location is the sample mean of the fallback, with the reason.
    sample_mean = Dict(:DistanceCovariance => "a distance of the returns has no centre",
                       :RankOneCovariance => "the trace that scales it is about the sample mean")
    kinds = filter(T -> parentmodule(T) === FL,
                   FL.traverse_concrete_subtypes(FL.AbstractCovarianceEstimator))
    @test length(kinds) > 20
    silent = [nameof(T)
              for T in kinds
              if which(FL.forecast_location, Tuple{T, Matrix{Float64}}) === fallback]
    # A new name here is an estimator that must state its centre with a method of
    # `forecast_location`, or join the list with a reason.
    @test Set(silent) == Set(keys(sample_mean))
end
