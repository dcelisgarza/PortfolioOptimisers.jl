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
# A robust estimator of a user, which counts its fits. Its location is the column medians, plus
# `drift` for each fit that it made, and its scatter is about that location. So with a drift each
# fit gives another answer, as an unseeded random search does, and the matrix and the location of
# two fits do not agree.
struct CountedRobust{C} <: FL.AbstractRobustCovarianceEstimator
    fits::Base.RefValue{Int}
    drift::Float64
    cache::C
end
function CountedRobust(; fits = Ref(0), drift = 0.0, cache = nothing)
    return CountedRobust(fits, drift, cache)
end
function StatsBase.fit(ce::CountedRobust, X::FL.MatNum; dims::Int = 1, mean = nothing,
                       kwargs...)
    ce.fits[] += 1
    X = isone(dims) ? X : permutedims(X)
    n = size(X, 1)
    mu = [median(view(X, :, j)) for j in axes(X, 2)] .+ ce.drift * ce.fits[]
    return FL.RobustCovarianceResult(; mu = mu, sigma = (X .- mu')' * (X .- mu') ./ n,
                                     d2 = ones(n), w = ones(n), outliers = falses(n),
                                     intensity = nothing)
end
# A counted robust estimator that holds weights, as the estimators of the library do. A weighted
# window gives it its own cut of the weights.
struct WeightedRobust{W} <: FL.AbstractRobustCovarianceEstimator
    ce::CountedRobust{Nothing}
    w::W
end
function FL.factory(ce::WeightedRobust, w::StatsBase.AbstractWeights, args...; kwargs...)
    return WeightedRobust(ce.ce, w)
end
function StatsBase.fit(ce::WeightedRobust, X::FL.MatNum; kwargs...)
    return StatsBase.fit(ce.ce, X; kwargs...)
end
# A robust estimator of a user whose fit gives a view and a wrapped matrix, which `copy` changes.
struct ViewRobust <: FL.AbstractRobustCovarianceEstimator end
function StatsBase.fit(::ViewRobust, X::FL.MatNum; dims::Int = 1, kwargs...)
    X = isone(dims) ? X : permutedims(X)
    n = size(X, 1)
    M = [median(view(X, :, j)) for j in axes(X, 2), _ in 1:1]
    mu = view(M, :, 1)
    return FL.RobustCovarianceResult(; mu = mu,
                                     sigma = Symmetric((X .- mu')' * (X .- mu') ./ n),
                                     d2 = ones(n), w = ones(n), outliers = falses(n),
                                     intensity = nothing)
end
# The state of an online estimator after a fold of the rows of `X`. `Online` is a declaration that
# `update_online_estimator` resolves, as `covariance_forecast_evaluation` does before its first step.
function buffered(est, X)
    return partial_fit!(FL.update_online_estimator(FL.Online(est; max_history = FL_T)), X)
end
# The types of a user, which extend the two public names by their qualified names. `MyCovariance` is about
# the column medians, and the two wrappers forward. `MySilentWrapper` states no shared fit.
struct MyCovariance{C} <: PortfolioOptimisers.AbstractCovarianceEstimator
    cache::C
end
MyCovariance(; cache = nothing) = MyCovariance(cache)
struct MyWrapper{C} <: PortfolioOptimisers.AbstractCovarianceEstimator
    ce::C
end
struct MySilentWrapper{C} <: PortfolioOptimisers.AbstractCovarianceEstimator
    ce::C
end
function Statistics.cov(::MyCovariance, X::PortfolioOptimisers.MatNum; dims::Int = 1,
                        kwargs...)
    X = isone(dims) ? X : permutedims(X)
    return scatter_about(X, column_medians(X))
end
function PortfolioOptimisers.forecast_location(::MyCovariance,
                                               X::PortfolioOptimisers.MatNum; dims::Int = 1,
                                               kwargs...)
    return column_medians(isone(dims) ? X : permutedims(X))
end
function Statistics.cov(ce::Union{MyWrapper, MySilentWrapper},
                        X::PortfolioOptimisers.MatNum; kwargs...)
    return cov(ce.ce, X; kwargs...)
end
function PortfolioOptimisers.forecast_location(ce::Union{MyWrapper, MySilentWrapper},
                                               X::PortfolioOptimisers.MatNum; kwargs...)
    return PortfolioOptimisers.forecast_location(ce.ce, X; kwargs...)
end
function PortfolioOptimisers.robust_fit_keywords(ce::MyWrapper)
    return PortfolioOptimisers.robust_fit_keywords(ce.ce)
end
# A prior of a user, which gives the result of the prior that it holds and states its shared fit.
struct MyPrior{P} <: PortfolioOptimisers.AbstractLowOrderPriorEstimator_Asset
    pe::P
end
function PortfolioOptimisers.prior(pe::MyPrior, X::PortfolioOptimisers.MatNum, args...;
                                   kwargs...)
    return prior(pe.pe, X, args...; kwargs...)
end
function PortfolioOptimisers.robust_fit_keywords(pe::MyPrior)
    return PortfolioOptimisers.robust_fit_keywords(pe.pe)
end
column_medians(X) = vec(median(X; dims = 1))
scatter_about(X, c) = (X .- c')' * (X .- c') ./ size(X, 1)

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
    on = buffered(ce, FL_TRAIN)
    @test fl_same(FL.forecast_location(on), mu)
    batch = covariance_forecast_evaluation(ce, FL_RD, FL_CV)
    online = covariance_forecast_evaluation(FL.Online(ce; max_history = FL_T), FL_RD,
                                            OnlineIndexWalkForward(FL_T, 20))
    @test online.mahalanobis_ratio ≈ batch.mahalanobis_ratio
    # A wrapper forwards, and a graphical lasso reads the centre of its `ce`.
    for wrapper in
        (PortfolioOptimisersCovariance(; ce = ce), GeodesicShrinkageCovariance(; ce = ce),
         ThresholdedCovariance(; ce = ce), GraphicalLassoCovariance(; ce = ce),
         WindowedCovariance(; ce = ce))
        @test FL.forecast_location(wrapper, FL_TRAIN) == mu
    end
    pre = GraphicalLassoCovariance(; ce = ExpWeightedCovariance(; centring = PreCentred()))
    @test iszero(FL.forecast_location(pre, FL_TRAIN))
    # A prior reads the location of its `ce`, also when it publishes another mean.
    rdt = FL.port_opt_view(FL_RD, 1:FL_T, :)
    @test FL.forecast_location(EmpiricalPrior(; ce = ce), rdt) == mu
    @test prior(EmpiricalPrior(; ce = ce), rdt).mu ≈ column_means(FL_TRAIN)
end

const FL_DRIFT = 1e-3
drifting() = CountedRobust(; drift = FL_DRIFT)

@testset "An evaluation fits a robust estimator once per step (#3187)" begin
    # A weighted window cuts the weights one time for each verb, and the fit is one.
    ce = drifting()
    w = eweights(1:FL_T, 0.01; scale = true)
    win = WindowedCovariance(; ce = WeightedRobust(ce, nothing), w = w, window = 50)
    res = covariance_forecast_evaluation(win, FL_RD, FL_CV; store_forecasts = true)
    @test ce.fits[] == 1
    @test only(res.location) ≈ column_medians(FL_TRAIN[151:200, :]) .+ FL_DRIFT
    @test only(res.sigma) ≈ scatter_about(FL_TRAIN[151:200, :], only(res.location))
    ce = CountedRobust()
    res = covariance_forecast_evaluation(ce, FL_RD, FL_CV)
    @test ce.fits[] == 1
    mu = column_medians(FL_TRAIN)
    S = scatter_about(FL_TRAIN, mu)
    ref = FL.covariance_forecast_step(S, FL_TEST, mu, nothing, FL.RealisedCovariance())
    @test only(res.mahalanobis_ratio) ≈ ref.mahalanobis_ratio
    # Three steps, in the batch arm and from the state of an online estimator.
    batch_cv, online_cv = IndexWalkForward(160, 20), OnlineIndexWalkForward(160, 20)
    wrap(ce) = PortfolioOptimisersCovariance(; ce = ce)
    pe(ce) = EmpiricalPrior(; ce = ce)
    for f in (identity, wrap, pe)
        ce = drifting()
        batch = covariance_forecast_evaluation(f(ce), FL_RD, batch_cv;
                                               store_forecasts = true)
        @test ce.fits[] == length(batch.sigma) == 3
        ce = drifting()
        online = covariance_forecast_evaluation(FL.Online(f(ce); max_history = 160), FL_RD,
                                                online_cv; store_forecasts = true)
        @test ce.fits[] == 3
        for (k, res) in Iterators.product(1:3, (batch, online))
            rows = FL_X[(20k - 19):(20k + 140), :]
            c = column_medians(rows) .+ k * FL_DRIFT
            @test res.location[k] ≈ c
            @test res.sigma[k] ≈ scatter_about(rows, c)
        end
    end
end

@testset "A wrapper takes the matrix and the location of one robust fit (#3187)" begin
    X = FL_TRAIN
    c = column_medians(X) .+ FL_DRIFT
    iv = fill(0.2, size(X)) .+ 0.01 .* rand(StableRNG(31871), size(X)...)
    wrappers = (identity, ce -> PortfolioOptimisersCovariance(; ce = ce),
                ce -> FL.CorrelationCovariance(; ce = ce),
                ce -> GeneralCovariance(; ce = ce),
                ce -> GeodesicShrinkageCovariance(; ce = ce),
                ce -> ThresholdedCovariance(; ce = ce),
                ce -> GraphicalLassoCovariance(; ce = ce),
                ce -> WindowedCovariance(; ce = ce),
                ce -> BlockDiagonalCovariance(; ce = ce), ce -> GerberCovariance(; ve = ce),
                ce -> KendallCovariance(; ve = ce))
    for wrap in wrappers
        # A wrapper can fit the estimator more than once for its matrix. The location adds none.
        alone = drifting()
        ref = cov(wrap(alone), X, nothing)
        ce = drifting()
        sigma, mu = FL.covariance_and_location(wrap(ce), X, nothing)
        @test 1 <= ce.fits[] <= alone.fits[]
        @test mu ≈ c
        # The first fit gives the matrix too, when it is the one fit of the call.
        if isone(alone.fits[])
            @test sigma ≈ ref
        end
        # The transposed sample.
        ce = drifting()
        st, mt = FL.covariance_and_location(wrap(ce), permutedims(X), nothing; dims = 2)
        @test st ≈ sigma && mt ≈ c
        # The read of a buffer.
        ce = drifting()
        on = buffered(wrap(ce), X)
        so, mo = FL.covariance_and_location(on)
        @test 1 <= ce.fits[] <= alone.fits[]
        @test so ≈ sigma && mo ≈ c
    end
    # The matrix of a wrapper that forwards is about the location that comes with it.
    for wrap in wrappers[[1, 2, 4, 6, 8]]
        sigma, mu = FL.covariance_and_location(wrap(drifting()), X, nothing)
        @test sigma ≈ scatter_about(X, mu)
    end
    # A window cuts the sample and the weights, and the two reads cut them alike.
    ce = drifting()
    sigma, mu = FL.covariance_and_location(WindowedCovariance(; ce = ce, window = 50), X,
                                           nothing)
    @test ce.fits[] == 1
    @test mu ≈ column_medians(X[151:200, :]) .+ FL_DRIFT
    @test sigma ≈ scatter_about(X[151:200, :], mu)
    # The implied volatilities scale the correlation of the robust fit.
    ce = drifting()
    sigma, mu = FL.covariance_and_location(ImpliedVolatility(; ce = ce, ppy = 252), X,
                                           nothing; iv = iv)
    @test ce.fits[] == 1 && mu ≈ c
    @test FL.cov2cor_nan!(copy(sigma)) ≈ FL.cov2cor_nan!(scatter_about(X, c))
    # A wrapper that keeps no state reads the buffer of the estimator that it holds.
    for wrap in (ce -> PortfolioOptimisersCovariance(; ce = ce),
                 ce -> GeodesicShrinkageCovariance(; ce = ce),
                 ce -> ThresholdedCovariance(; ce = ce))
        ce = drifting()
        folded = buffered(ce, X)
        sigma, mu = FL.covariance_and_location(wrap(folded))
        @test ce.fits[] == 1 && mu ≈ c
        @test sigma ≈ cov(wrap(drifting()), X, nothing)
    end
end

@testset "A prior takes the matrix and the location of one robust fit (#3187)" begin
    rng = StableRNG(31872)
    F = 0.01 .* randn(rng, FL_T, 2)
    X = F * [1.0 0.5 0.2; 0.1 0.8 0.4] .+ 0.002 .* randn(rng, FL_T, FL_N)
    rd = ReturnsResult(; nx = ["a", "b", "c"], X = X, nf = ["f", "g"], F = F)
    empirical(ce) = EmpiricalPrior(; ce = ce)
    factor(ce) = FactorPrior(; pe = empirical(ce))
    c = column_medians(X) .+ FL_DRIFT
    cf = column_medians(F) .+ FL_DRIFT
    for make in (empirical, ce -> HighOrderPriorEstimator(; pe = empirical(ce)))
        ce = drifting()
        pr, mu = FL.prior_and_location(make(ce), rd)
        @test ce.fits[] == 1 && mu ≈ c
        @test pr.sigma ≈ scatter_about(X, c)
    end
    # An investment horizon fits the logarithms of the returns.
    ce = drifting()
    pr, mu = FL.prior_and_location(EmpiricalPrior(; ce = ce, horizon = 5), rd)
    lc = column_medians(log1p.(X)) .+ FL_DRIFT
    @test ce.fits[] == 1
    @test mu ≈ expm1.(5 .* lc .+ 2.5 .* diag(scatter_about(log1p.(X), lc)))
    # A factor prior lifts the location of its factors, `M c_f + b`.
    for make in (factor, ce -> HighOrderPriorEstimator(; pe = factor(ce)),
                 ce -> HighOrderFactorPriorEstimator(; pe = factor(ce)))
        ce = drifting()
        pr, mu = FL.prior_and_location(make(ce), rd)
        @test ce.fits[] == 1
        # `f_sigma` reads the factor block of the low order prior. The `f_pr` of a high order
        # prior is `nothing` with no factor co-moments, as the docstring of `HighOrderPrior` states.
        @test pr.f_sigma ≈ scatter_about(F, cf)
        @test mu ≈ pr.rr.M * cf .+ pr.rr.b
    end
    # The state of an online prior: a buffer, and rows that the prior carries.
    wrapped(ce) = empirical(PortfolioOptimisersCovariance(; ce = ce))
    for fold in (ce -> buffered(empirical(ce), X), ce -> partial_fit!(empirical(ce), X),
                 ce -> partial_fit!(wrapped(ce), X))
        ce = drifting()
        pr, mu = FL.prior_and_location(fold(ce))
        @test ce.fits[] == 1 && mu ≈ c
        @test pr.sigma ≈ scatter_about(X, c)
    end
end

@testset "A prior takes one fit of the robust part that its two moments share (#3187)" begin
    X = FL_TRAIN
    rd = ReturnsResult(; nx = ["a", "b", "c"], X = X)
    view = LinearConstraintEstimator(; val = "a == 0.017")
    sets = UniverseSets(; dict = Dict("nx" => ["a", "b", "c"]))
    both(ce) = EmpiricalPrior(; me = RobustExpectedReturns(; ce = ce), ce = ce)
    # An entropy pooling prior folds in the buffer of `Online` alone.
    bare(pe) = partial_fit!(pe, X)
    online(pe) = buffered(pe, X)
    for (make, fold) in ((both, bare), (both, online),
                         (ce -> HighOrderPriorEstimator(; pe = both(ce)), bare),
                         (ce -> BlackLittermanPrior(; pe = both(ce), views = view, sets = sets), bare),
                         (ce -> EntropyPoolingPrior(; pe = both(ce), mu_views = view, sets = sets), online),
                         (ce -> MeucciEntropyPoolingPrior(; pe = both(ce), mu_views = view, sets = sets),
                          online))
        ce = drifting()
        pr, mu = FL.prior_and_location(make(ce), rd)
        @test ce.fits[] == 1
        # The centre of the one fit is the mean, and a prior with views is about its own mean.
        @test mu ≈ pr.mu
        # The read with no data.
        ce = drifting()
        on, mo = FL.prior_and_location(fold(make(ce)))
        @test ce.fits[] == 1
        @test mo ≈ mu && on.sigma ≈ pr.sigma
    end
end

@testset "A record of robust fits (#3187)" begin
    X = FL_TRAIN
    ce = drifting()
    kw = FL.robust_fit_keywords(ce)
    # A prior passes on the record that it got, and passes no keyword when it got none.
    @test FL.robust_fit_keywords(kw.robust_fits).robust_fits === kw.robust_fits
    @test FL.robust_fit_keywords(nothing) === (;)
    sigma = cov(ce, X; kw...)
    ref = copy(sigma)
    # A caller can write into the matrix, and the next read gets the fit as it was.
    sigma .= 0
    @test cov(ce, X; kw...) == ref
    @test cor(ce, permutedims(X); dims = 2, kw...) ≈ FL.cov2cor_nan!(copy(ref))
    @test ce.fits[] == 1
    # Another sample, another centre and another configuration are other fits.
    cov(ce, X[2:end, :]; kw...)
    @test ce.fits[] == 2
    cov(ce, X; mean = zeros(1, FL_N), kw...)
    @test ce.fits[] == 3
    other = CountedRobust(; drift = 2 * FL_DRIFT)
    cov(other, X; kw...)
    @test other.fits[] == 1
    # Two copies of one configuration are the same, also with two copies of its weights.
    w = eweights(1:FL_T, 0.01; scale = true)
    kw = FL.robust_fit_keywords(TylerCovariance(; w = w))
    cov(TylerCovariance(; w = w), X; kw...)
    cov(TylerCovariance(; w = deepcopy(w)), X; kw...)
    @test length(kw.robust_fits.fits) == 1
    # A weighted window gives each verb its own copy of the weights, and the fit is one.
    win = WindowedCovariance(; ce = TylerCovariance(), w = w, window = 50)
    kw = FL.robust_fit_keywords(win)
    sigma = cov(win, X; kw...)
    mu = FL.forecast_location(win, X; kw...)
    @test length(kw.robust_fits.fits) == 1
    fit = StatsBase.fit(TylerCovariance(; w = eweights(1:50, 0.01; scale = true)),
                        X[151:200, :])
    @test sigma ≈ fit.sigma && mu ≈ fit.mu
    # The read from the record has the type of the fit, and so has the fit that writes it.
    rec = FL.RobustFitRecord()
    for _ in 1:2
        @test (@inferred FL.robust_moments(rec, other, X)) isa
              Tuple{Matrix{Float64}, Vector{Float64}}
    end
    @test length(rec.fits) == 1
    # A fit that gives a view is read back as its copy.
    rec = FL.RobustFitRecord()
    for _ in 1:2
        sigma, mu = FL.robust_moments(rec, ViewRobust(), X)
        @test mu ≈ column_medians(X) && sigma ≈ scatter_about(X, mu)
    end
    @test length(rec.fits) == 1
    sigma, mu = FL.covariance_and_location(PortfolioOptimisersCovariance(;
                                                                         ce = ViewRobust()),
                                           X, nothing)
    @test mu ≈ column_medians(X) && sigma ≈ scatter_about(X, mu)
    # With no record, each call is a fit. An estimator with no robust part gets no keyword.
    n = ce.fits[]
    cov(ce, X)
    FL.forecast_location(ce, X)
    @test ce.fits[] == n + 2
    for est in (Covariance(), PortfolioOptimisersCovariance(), GerberCovariance(),
                GraphicalLassoCovariance(), BlockDiagonalCovariance(), EmpiricalPrior(),
                FactorPrior(), HighOrderPriorEstimator(), HighOrderFactorPriorEstimator())
        @test FL.robust_fit_keywords(est) === (;)
    end
end

@testset "An opinion pool gives no record to its opinions (#3187)" begin
    # The opinions can run in parallel, and a record takes one writer. A host whose other part is
    # robust gives its record to each part, also to a mean that comes from a pool.
    X = FL_TRAIN
    view = LinearConstraintEstimator(; val = "a == 0.017")
    sets = UniverseSets(; dict = Dict("nx" => ["a", "b", "c"]))
    ce = drifting()
    pool = OpinionPoolingPrior(;
                               pes = [EntropyPoolingPrior(; pe = EmpiricalPrior(; ce = ce),
                                                          mu_views = view, sets = sets)])
    ref = prior(pool, X)
    n = ce.fits[]
    @test n > 0
    rec = FL.RobustFitRecord()
    pr = prior(pool, X; robust_fits = rec)
    @test isempty(rec.fits) && ce.fits[] == 2n
    @test pr.w ≈ ref.w && pr.mu ≈ ref.mu
    # The one fit in the record of the host is that of its `ce`.
    host = drifting()
    pe = EmpiricalPrior(; me = PriorExpectedReturns(; pe = pool), ce = host)
    _, mu = FL.prior_and_location(pe, ReturnsResult(; nx = ["a", "b", "c"], X = X))
    @test host.fits[] == 1 && mu ≈ column_medians(X) .+ FL_DRIFT
end

@testset "A robust centre in `me` is one fit too (#3187)" begin
    X = FL_TRAIN
    c = column_medians(X) .+ FL_DRIFT
    rob(ce) = RobustExpectedReturns(; ce = ce)
    of_prior(pe) = PriorExpectedReturns(; pe = pe)
    centred(ce) = EmpiricalPrior(; me = rob(ce))
    L = log1p.(X)
    lc = column_medians(L) .+ FL_DRIFT
    view = LinearConstraintEstimator(; val = "a == 0.017")
    sets = UniverseSets(; dict = Dict("nx" => ["a", "b", "c"]))
    # Each `me` that holds a robust fit, and the centre that it gives where a formula states it.
    centres = ((rob, c),
               (ce -> ExcessExpectedReturns(; me = rob(ce), rf = 0.01), c .- 0.01),
               (ce -> WindowedExpectedReturns(; me = rob(ce)), c),
               (ce -> VarianceExpectedReturns(; ce = ce), diag(scatter_about(X, c))),
               (ce -> StandardDeviationExpectedReturns(; ce = ce),
                sqrt.(diag(scatter_about(X, c)))),
               (ce -> EquilibriumExpectedReturns(; ce = ce), nothing),
               (ce -> ShrunkExpectedReturns(; me = rob(ce)), nothing),
               (ce -> ShrunkExpectedReturns(; ce = ce), nothing),
               (ce -> ShrunkExpectedReturns(; me = rob(ce), ce = ce), nothing),
               (ce -> PriorExpectedReturns(; pe = EmpiricalPrior(; me = rob(ce))), c),
               # The mean of a prior with a horizon reads the variances of `ce`. The adapter
               # takes it to one period, so the two exponents are those of one period.
               (ce -> of_prior(EmpiricalPrior(; ce = ce, horizon = 5)),
                expm1.(column_means(L) .+ 0.5 .* diag(scatter_about(L, lc)))),
               (ce -> of_prior(EmpiricalPrior(; me = rob(ce), ce = ce, horizon = 5)),
                expm1.(lc .+ 0.5 .* diag(scatter_about(L, lc)))),
               # The mean of these priors comes from the prior that they hold.
               (ce -> of_prior(HighOrderPriorEstimator(; pe = centred(ce))), c),
               (ce -> of_prior(BlackLittermanPrior(; pe = EmpiricalPrior(; ce = ce),
                                                   views = view, sets = sets)), nothing),
               (ce -> of_prior(EntropyPoolingPrior(; pe = centred(ce), mu_views = view,
                                                   sets = sets)), nothing),
               (ce -> of_prior(MeucciEntropyPoolingPrior(; pe = centred(ce),
                                                         mu_views = view, sets = sets)),
                nothing),
               # A prior of a user states its shared fit by its own method.
               (ce -> of_prior(MyPrior(EmpiricalPrior(; ce = ce))), column_means(X)))
    for (centre, ref) in centres
        ce = drifting()
        sigma, mu = FL.covariance_and_location(Covariance(; me = centre(ce)), X, nothing)
        @test ce.fits[] == 1
        @test isnothing(ref) || mu ≈ ref
        # The matrix is about the location that comes with it, up to the divisor of the counts.
        ratio = sigma ./ scatter_about(X, mu)
        @test all(≈(ratio[1]), ratio) && 1 <= ratio[1] < 1.02
        # The read of a buffer.
        ce = drifting()
        on = buffered(Covariance(; me = centre(ce)), X)
        so, mo = FL.covariance_and_location(on)
        @test ce.fits[] == 1
        @test so ≈ sigma && mo ≈ mu
    end
    # The wrappers, and the estimators that scale by the deviations of a `ve`.
    simple(ce) = SimpleVariance(; me = rob(ce))
    for wrap in (ce -> PortfolioOptimisersCovariance(; ce = Covariance(; me = rob(ce))),
                 ce -> GeneralCovariance(; ce = Covariance(; me = rob(ce))),
                 ce -> WindowedCovariance(; ce = Covariance(; me = rob(ce))),
                 ce -> GerberCovariance(; ve = simple(ce)),
                 ce -> KendallCovariance(; ve = WindowedVariance(; ve = simple(ce))))
        alone = drifting()
        cov(wrap(alone), X, nothing)
        ce = drifting()
        _, mu = FL.covariance_and_location(wrap(ce), X, nothing)
        @test 1 <= ce.fits[] <= alone.fits[]
        @test mu ≈ c
    end
    # Three steps of an evaluation, in the two arms. The carry of a bare prior expands.
    batch_cv = IndexWalkForward(160, 20; expand_train = true)
    online_cv = OnlineIndexWalkForward(160, 20)
    single(ce) = Covariance(; me = rob(ce))
    priors = (ce -> EmpiricalPrior(; ce = single(ce)),
              ce -> EmpiricalPrior(; me = rob(ce), ce = ce),
              ce -> EmpiricalPrior(; me = rob(ce), ce = single(ce)))
    for (f, online) in ((single, ce -> FL.Online(single(ce); max_history = FL_T + 20)),
                        zip(priors, priors)...)
        for (est, cv) in ((f, batch_cv), (online, online_cv))
            ce = drifting()
            res = covariance_forecast_evaluation(est(ce), FL_RD, cv; store_forecasts = true)
            @test ce.fits[] == length(res.sigma) == 3
            for k in 1:3
                ck = column_medians(FL_X[1:(20k + 140), :]) .+ k * FL_DRIFT
                @test res.location[k] ≈ ck
                r = res.sigma[k] ./ scatter_about(FL_X[1:(20k + 140), :], ck)
                @test all(≈(r[1]), r)
            end
        end
    end
end

@testset "A window that a robust fit cannot read is unscored in the two arms (#3187)" begin
    ce = MinimumCovarianceDeterminant()
    # Asset 2 is constant over the first window, and it trades from row 61.
    X = 0.01 .* randn(StableRNG(31874), 200, 3) .+ 0.001
    Z = copy(X)
    Z[1:60, 2] .= 0
    names = ["a", "b", "c"]
    constant, short = ReturnsResult(; nx = names, X = Z), ReturnsResult(; nx = names,
                                                                        X = X)
    centred = SimpleVariance(; me = RobustExpectedReturns(; ce = ce))
    # A bare prior folds and carries its rows, and it is not the refit of `Online`.
    priors = (EmpiricalPrior(; ce = ce), EmpiricalPrior(; ce = ce, horizon = 5),
              EmpiricalPrior(; ce = PortfolioOptimisersCovariance(; ce = ce)),
              EmpiricalPrior(; ce = GerberCovariance(; ve = centred)),
              EmpiricalPrior(; ce = Covariance(; me = RobustExpectedReturns(; ce = ce))),
              HighOrderPriorEstimator(; pe = EmpiricalPrior(; ce = ce)))
    # The buffer of a high order prior is that of the prior that it holds.
    refit(pe) = FL.Online(pe; max_history = 200)
    refit(pe::HighOrderPriorEstimator) = HighOrderPriorEstimator(; pe = refit(pe.pe))
    # A first window of three rows is below the limit of the fit.
    for (rd, w) in ((constant, 60), (short, 3)), pe in priors
        batch = covariance_forecast_evaluation(pe, rd,
                                               IndexWalkForward(w, 20; expand_train = true))
        for est in (pe, refit(pe))
            online = covariance_forecast_evaluation(est, rd, OnlineIndexWalkForward(w, 20))
            @test first(batch.n_valid) == first(online.n_valid) == 0
            @test last(batch.n_valid) == 3
            @test online.n_valid == batch.n_valid
            @test fl_same(online.mahalanobis_ratio, batch.mahalanobis_ratio)
        end
    end
    # A bare estimator and its wrappers give a singular window the same outcome.
    for est in (ce, PortfolioOptimisersCovariance(; ce = ce),
                GeodesicShrinkageCovariance(; ce = ce), GerberCovariance(; ve = centred),
                Covariance(; me = RobustExpectedReturns(; ce = ce)))
        batch = covariance_forecast_evaluation(est, constant,
                                               IndexWalkForward(60, 20;
                                                                expand_train = true))
        online = covariance_forecast_evaluation(FL.Online(est; max_history = 200), constant,
                                                OnlineIndexWalkForward(60, 20))
        @test first(batch.n_valid) == 0 && last(batch.n_valid) == 3
        @test online.n_valid == batch.n_valid
        @test fl_same(online.mahalanobis_ratio, batch.mahalanobis_ratio)
    end
end

@testset "A gap in a factor return leaves the step scored (#3187)" begin
    rng = StableRNG(31872)
    F = 0.01 .* randn(rng, FL_T + 20, 2)
    X = F * [1.0 0.5 0.2; 0.1 0.8 0.4] .+ 0.002 .* randn(rng, FL_T + 20, FL_N)
    data(X, F) = ReturnsResult(; nx = ["a", "b", "c"], X = X, nf = ["f", "g"], F = F)
    keep = setdiff(1:(FL_T + 20), 7)
    # The forecast over the gap is the one of the window with no such row.
    for pe in (FactorPrior(), HighOrderPriorEstimator(; pe = FactorPrior()),
               HighOrderFactorPriorEstimator())
        ref = covariance_forecast_evaluation(pe, data(X[keep, :], F[keep, :]),
                                             IndexWalkForward(FL_T - 1, 20);
                                             store_forecasts = true)
        # A gap in one factor, and in each factor of the row.
        for gap in (1:1, 1:2)
            G = copy(F)
            G[7, gap] .= NaN
            res = covariance_forecast_evaluation(pe, data(X, G), FL_CV;
                                                 store_forecasts = true)
            @test only(res.n_valid) == FL_N
            @test only(res.location) ≈ only(ref.location)
            @test only(res.sigma) ≈ only(ref.sigma)
            @test res.mahalanobis_ratio ≈ ref.mahalanobis_ratio
        end
    end
    # A robust factor prior is fitted once, over the rows that the prior kept.
    G = copy(F)
    G[7, 1] = NaN
    ce = drifting()
    pe = FactorPrior(; pe = EmpiricalPrior(; ce = ce))
    pr, mu = FL.prior_and_location(pe, FL.port_opt_view(data(X, G), 1:FL_T, :))
    @test ce.fits[] == 1
    cf = column_medians(F[setdiff(1:FL_T, 7), :]) .+ FL_DRIFT
    @test mu ≈ pr.rr.M * cf .+ pr.rr.b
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
        c = FL.forecast_location(ve, Z; amsk = amsk)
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

@testset "A type of a user states its location by the public names (#3187)" begin
    @test Base.ispublic(PortfolioOptimisers, :forecast_location)
    @test Base.ispublic(PortfolioOptimisers, :robust_fit_keywords)
    c = column_medians(FL_TRAIN)
    S = scatter_about(FL_TRAIN, c)
    step(c) = covariance_forecast_step(S, FL_TEST, c, nothing, RealisedCovariance())
    ref, old = step(c), step(column_means(FL_TRAIN))
    @test !isapprox(ref.mahalanobis_ratio, old.mahalanobis_ratio; rtol = 1e-3)
    # Alone, in a buffer, in a wrapper of the library and in a prior, the score is about the
    # medians.
    online = OnlineIndexWalkForward(FL_T, 20)
    my = MyCovariance()
    for (est, cv) in
        ((my, FL_CV), (Online(my; max_history = FL_T), online), (MyWrapper(my), FL_CV),
         (PortfolioOptimisersCovariance(; ce = my), FL_CV),
         (EmpiricalPrior(; ce = my), FL_CV), (EmpiricalPrior(; ce = my), online))
        res = covariance_forecast_evaluation(est, FL_RD, cv; store_forecasts = true)
        @test only(res.location) ≈ c
        @test only(res.sigma) ≈ S
        @test only(res.mahalanobis_ratio) ≈ ref.mahalanobis_ratio
        @test only(res.qlike) ≈ ref.qlike
    end
    # The default panel method calls the first method over the Coverage Universe.
    Z = copy(FL_TRAIN)
    Z[5, 2] = NaN
    pnl = AssetPanel(; amsk = trues(FL_T, FL_N), emsk = trues(FL_T, FL_N))
    cz = PortfolioOptimisers.forecast_location(my, Z, pnl)
    @test isnan(cz[2]) && cz[[1, 3]] ≈ c[[1, 3]]
    # A wrapper that states the keywords has one fit, and one that states none has two.
    for (wrap, fits) in
        ((MyWrapper, 1), (ce -> PortfolioOptimisersCovariance(; ce = MyWrapper(ce)), 1),
         (MySilentWrapper, 2))
        ce = drifting()
        res = covariance_forecast_evaluation(wrap(ce), FL_RD, FL_CV; store_forecasts = true)
        @test ce.fits[] == fits
        @test only(res.sigma) ≈ scatter_about(FL_TRAIN, c .+ FL_DRIFT)
        @test only(res.location) ≈ c .+ fits * FL_DRIFT
    end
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
