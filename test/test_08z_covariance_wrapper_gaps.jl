#=
A covariance estimator that holds another one passes the sample, the panel, the masks and the
keywords to it, so it must answer each question about them as the inner estimator does. This file
drives each wrapper of the library over each kind of inner estimator:

  - a gap before the window of a windowed estimator, and a gap inside it;
  - the two orientations, with each keyword that has the axes of the sample;
  - the location that the forecast is about;
  - an inner estimator of a user, whose `cov` takes the matrix and no keyword.

A mask that excludes no cell must give the bits that no mask gives, for each masked estimator.

Issue #3031: a `GeodesicShrinkageCovariance` turned the sample and not the keywords, and its
forecast location was the column means whatever its inner estimator was. Issue #3040: `var` and
`std` of a `WindowedCovariance` over a panel reduced the whole sample, so a gap before the window
removed the asset, and the gap fill value of the window was the one of a plain estimator.
Issue #3042: the reduce-and-expand route of a plain estimator cut the sample to the covered assets,
and some of its keywords kept each asset and each observation. The co-moments of the factors of a
prior read the keywords of the assets. Issue #3145: a prior with `dims = 2` turned the returns and not
the masks or `iv`. Issue #3154: a window cut a mask, `iv` or a panel by position, with no check of its
rows. Issue #3198: a variance series read a mask as numbers, and a wrapper passed an index window the
rows that the series had not reached.
=#
using Test, PortfolioOptimisers, Statistics, LinearAlgebra, StableRNGs, StatsBase

const PO = PortfolioOptimisers

const T, N, W = 60, 4, 30
const X = 0.01 .* randn(StableRNG(3040), T, N) .+ [0.001 0.002 -0.003 0.004]
const IV = 0.2 .+ 0.01 .* abs.(randn(StableRNG(3031), T, N))
# Asset 2 has a gap before the window, and asset 3 has one inside it.
const X_OUT = (Z = copy(X); Z[7, 2] = NaN; Z)
const X_IN = (Z = copy(X); Z[50, 3] = NaN; Z)
# Asset 4 lists late, and the estimation mask leaves some observations of asset 1 out.
const AMSK = (A = trues(T, N); A[1:12, 4] .= false; A)
const EMSK = (E = copy(AMSK); E[1:3:T, 1] .= false; E)
full_panel(n) = AssetPanel(; amsk = trues(n, N), emsk = trues(n, N))
const PNL = full_panel(T)
turned(x) = permutedims(x)
same(a, b) = size(a) == size(b) && isapprox(a, b; nans = true, rtol = 1e-10)

windowed(ce) = WindowedCovariance(; ce = ce, window = W)
geodesic(ce) = GeodesicShrinkageCovariance(; ce = ce)
correlation(ce) = CorrelationCovariance(; ce = ce)
processed(ce) = PortfolioOptimisersCovariance(; ce = ce)
# The variances of the first are those of its inner estimator, and the second fits its own.
lasso(ce) = GraphicalLassoCovariance(; ce = ce)
fulllasso(ce) = GraphicalLassoCovariance(; ce = ce, penalty = FullMatrixPenalty())
thresholded(ce) = ThresholdedCovariance(; ce = ce, t = 0.1)
function blocks(ce)
    return BlockDiagonalCovariance(; ce = ce, links = CorrelationLinks(; t = 0.25),
                                   min_group_cor = nothing)
end

const EW = ExpWeightedCovariance(; min_obs = 5)
const PRE = ExpWeightedCovariance(; min_obs = 5, centring = PreCentred())
const POLICY = Covariance(; cvg = CoveragePolicy())
const REGIME = RegimeAdjustedExpWeightedCovariance(; min_obs = 5)
const PLAIN = Covariance()
const AWARE = (EW, POLICY, REGIME)
# The panel states the masks that the keywords above state.
const PNL_GAPS = AssetPanel(; amsk = AMSK, emsk = EMSK)
const WTS = pweights(range(0.5, 1.5; length = T))
const WEIGHTED = Covariance(; w = WTS, cvg = CoveragePolicy())

# The least that an estimator of a user can define: `cov` of a matrix, with no keyword.
struct MatrixOnlyCov <: PO.AbstractCovarianceEstimator end
Statistics.cov(::MatrixOnlyCov, X::PO.MatNum) = cov(Matrix(X); dims = 1)
# The same estimator, which accepts each keyword and reads none, not even `dims`.
struct DeafCov <: PO.AbstractCovarianceEstimator end
Statistics.cov(::DeafCov, X::PO.MatNum; kwargs...) = cov(Matrix(X); dims = 1)
# A mean whose count reads the keywords of the fit, which must have the axes of the sample.
struct CountingMean <: PO.AbstractExpectedReturnsEstimator end
function Statistics.mean(::CountingMean, X::PO.MatNum; dims::Int = 1, kwargs...)
    return mean(X; dims = dims)
end
function PO.effective_observation_count(::CountingMean, X::PO.MatNum; iv, kwargs...)
    @assert size(iv) == size(X)
    return count(>(0.2), view(iv, :, 1))
end
# A mean that waits for the choice of a pinned prior.
struct PendingMean <: PO.AbstractExpectedReturnsEstimator end
PO.pending_choice(::PendingMean) = true
# Weights that resolve on the window, and refuse the centre of a fit.
struct RampNoMean <: PO.AbstractDynamicWeights end
function PO.get_observation_weights(::RampNoMean, X::AbstractMatrix; dims::Int = 1,
                                    kwargs...)
    @assert !haskey(kwargs, :mean)
    return pweights(collect(1.0:size(X, dims)))
end

# A correlation that reads the estimation mask. The library reads that mask in the regime factor of
# a regime-adjusted estimator, which is one number for all assets, so it leaves the correlation.
struct EstimatedRowsCor <: PO.AbstractCovarianceEstimator end
function Statistics.cor(::EstimatedRowsCor, X::PO.MatNum; dims::Int = 1,
                        emsk = trues(size(X)), kwargs...)
    return cor(X .* emsk; dims = dims)
end

# Each entry is a wrapper, `true` when it cuts the sample to the window, and the inner
# estimators. A nest of wrappers takes one gap-aware inner estimator, to compile less.
const ALL = (AWARE..., PLAIN)
const WRAPPERS = ((processed, false, ALL), (correlation, false, ALL),
                  (geodesic, false, ALL), (windowed, true, ALL), (lasso, false, ALL),
                  (thresholded, false, ALL), (fulllasso, false, (EW, PLAIN)),
                  (lasso ∘ windowed, true, (EW, PLAIN)),
                  (processed ∘ windowed, true, (EW, PLAIN)),
                  (geodesic ∘ windowed, true, (EW, PLAIN)),
                  (thresholded ∘ windowed, true, (EW, PLAIN)),
                  (windowed ∘ geodesic, true, (EW, PLAIN)),
                  (processed ∘ correlation ∘ windowed, true, (EW, PLAIN)))

@testset "A wrapper answers for the gaps of its inner estimator" begin
    for (wrap, cuts, inners) in WRAPPERS, inner in inners
        ce = wrap(inner)
        aware = inner !== PLAIN
        @test isnan(PO.gap_fill_value(ce)) == aware
        @test PO.reads_active_mask(ce) == aware
        @test PO.reduces_each_window(ce) == !(aware || cuts)
        # The masks of the fold are the ones of the inner estimator.
        @test keys(PO.fold_mask_keywords(ce, AMSK, EMSK)) ==
              keys(PO.fold_mask_keywords(inner, AMSK, EMSK))
        for (Z, gap, before) in ((X_OUT, 2, true), (X_IN, 3, false), (X, 0, false))
            sigma = cov(ce, Z, PNL)
            v = var(ce, Z, PNL)
            # An asset with a gap keeps a variance when the inner estimator reads gaps, and
            # when the gap is before the window that the wrapper keeps.
            @test isfinite.(vec(v)) == [i != gap || aware || (cuts && before) for i in 1:N]
            @test same(v, reshape(diag(sigma), 1, :))
            @test same(std(ce, Z, PNL), sqrt.(v))
            @test same(var(ce, turned(Z), PNL; dims = 2), turned(v))
            @test same(std(ce, turned(Z), PNL; dims = 2), turned(sqrt.(v)))
            vs = PO.variance_series(ce, Z, PNL)
            @test same(vs[T, :], vec(v))
            @test same(PO.variance_series(ce, turned(Z), PNL; dims = 2), turned(vs))
        end
        if aware
            # A gap-aware wrapper takes the gap with no panel, also inside a composite that
            # refuses the gap for a plain inner estimator.
            for Z in (X_OUT, X_IN)
                @test all(isfinite, diag(cov(processed(ce), Z; amsk = trues(T, N))))
            end
        else
            @test_throws IsNonFiniteError cov(processed(ce), X_IN)
        end
    end
end

@testset "A row of a series whose window covers no asset is NaN through each wrapper" begin
    Z = copy(X)
    Z[1, :] .= NaN
    for wrap in (geodesic, correlation, lasso, fulllasso, thresholded)
        ce = wrap(WindowedCovariance(; ce = PLAIN, window = 10))
        @test !PO.covers_an_asset(ce, Z[1:10, :], nothing)
        @test PO.covers_an_asset(ce, Z[1:11, :], nothing)
        vs = PO.variance_series(ce, Z, PNL)
        @test all(isnan, vs[1:10, :])
        @test all(isfinite, vs[11:T, :])
        # The series of a window over the wrapper reads the same rows.
        @test same(PO.variance_series(WindowedCovariance(; ce = ce, window = T), Z, PNL),
                   vs)
    end
end

@testset "The keywords that have the axes of the sample turn with it" begin
    m = mean(X; dims = 1) .+ 0.001
    for (wrap, _, inners) in WRAPPERS, verb in (cov, cor, var, std)
        turn = verb in (var, std) ? turned : identity
        for inner in filter(!=(PLAIN), inners)
            ce = wrap(inner)
            kws = if inner === REGIME
                (; amsk = AMSK, emsk = EMSK)
            else
                (; amsk = AMSK)
            end
            @test same(turn(verb(ce, turned(X); dims = 2, map(turned, kws)...)),
                       verb(ce, X; kws...))
            @test same(turn(verb(ce, turned(X_OUT), PNL; dims = 2, amsk = turned(AMSK))),
                       verb(ce, X_OUT, PNL; amsk = AMSK))
        end
        ce = wrap(PLAIN)
        @test same(turn(verb(ce, turned(X); dims = 2, mean = turned(m))),
                   verb(ce, X; mean = m))
        @test same(turn(verb(ce, turned(X), PNL; dims = 2, mean = turned(m))),
                   verb(ce, X, PNL; mean = m))
    end
    # The implied volatilities, and the `mean` that `ImpliedVolatility` gives to its estimator.
    iv = ImpliedVolatility(; ppy = 252, predictor = ImpliedVolatilityPremium())
    for wrap in (identity, processed, correlation, geodesic, windowed, lasso, fulllasso),
        verb in (cov, cor)

        ce = wrap(iv)
        ref = verb(ce, X; iv = IV, ivpa = 1.1, mean = m)
        @test same(verb(ce, turned(X); dims = 2, iv = turned(IV), ivpa = 1.1,
                        mean = turned(m)), ref)
        @test same(verb(ce, turned(X), PNL; dims = 2, iv = turned(IV), ivpa = 1.1,
                        mean = turned(m)), ref)
    end
    # The variance series turn the keywords of each fit too.
    for ce in (PLAIN, processed(PLAIN), geodesic(PLAIN), geodesic(windowed(PLAIN)),
               correlation(windowed(PLAIN)), lasso(PLAIN), fulllasso(windowed(PLAIN)))
        ref = PO.variance_series(ce, X, PNL; mean = m)
        @test same(PO.variance_series(ce, turned(X), PNL; dims = 2, mean = turned(m)),
                   turned(ref))
    end
    # The estimators that turn the sample themselves.
    # `ve` and `me` read the mask, so asset 4 has the deviation of its active observations.
    slots = (; ve = SimpleVariance(; cvg = CoveragePolicy()),
             me = SimpleExpectedReturns(; cvg = CoveragePolicy()))
    for ce in (GerberCovariance(; slots...), SmythBrobyCovariance(; slots...),
               GerberIQCovariance(; slots...))
        @test !same(cov(ce, X; amsk = AMSK), cov(ce, X))
        for verb in (cov, cor)
            @test same(verb(ce, turned(X); dims = 2, amsk = turned(AMSK)),
                       verb(ce, X; amsk = AMSK))
        end
    end
    for est in (Coskewness(), Cokurtosis())
        f = if isa(est, Coskewness)
            (a...; k...) -> first(coskewness(a...; k...))
        else
            cokurtosis
        end
        @test same(f(est, turned(X); dims = 2, mean = turned(m)), f(est, X; mean = m))
        @test same(f(est, turned(X); dims = 2, mean = m), f(est, X; mean = m))
    end
    # The count of a shrunk mean reads the keywords that turned.
    for alg in (JamesStein(), BayesStein(), BodnarOkhrinParolya())
        est = ShrunkExpectedReturns(; me = CountingMean(), ce = PLAIN, shr = alg)
        @test same(mean(est, turned(X); dims = 2, iv = turned(IV)),
                   turned(mean(est, X; iv = IV)))
    end
    # The helper turns the four keywords that have the axes of the sample.
    kw = (; amsk = AMSK, emsk = EMSK, iv = IV, mean = m, ivpa = 1.1, strict = true)
    @test PO.dims_oriented_keywords(1; kw...) === kw
    kt = PO.dims_oriented_keywords(2; kw...)
    @test keys(kt) == keys(kw)
    @test kt.amsk == turned(AMSK) && kt.emsk == turned(EMSK)
    @test kt.iv == turned(IV) && kt.mean == m
    # The centre of the assets is one row, in each form that the caller can state it.
    @test all(PO.dims_oriented_mean(2, x) == m for x in (m, turned(m), vec(m)))
    @test PO.dims_oriented_mean(1, m) === m && isnothing(PO.dims_oriented_mean(2, nothing))
    for ce in (processed(PLAIN), geodesic(PLAIN), correlation(processed(PLAIN))),
        x in (m, turned(m), vec(m))

        @test same(cov(ce, turned(X); dims = 2, mean = x), cov(ce, X; mean = m))
    end
    @test kt.ivpa === 1.1 && kt.strict
    @test PO.dims_oriented_keywords(2; mean = 0, iv = nothing) == (; mean = 0, iv = nothing)
    @test PO.dims_oriented_keywords(2) == (;)
    @test_throws DomainError PO.dims_oriented_keywords(3; mean = m)
    # An estimator of another package has no check of `dims` of its own.
    @test_throws DomainError cov(geodesic(StatsBase.SimpleCovariance()), X; dims = 3)
end

@testset "The location of a wrapper is the one of its inner estimator" begin
    for (wrap, cuts, inners) in WRAPPERS, inner in (PRE, inners...)
        ce = wrap(inner)
        rows = cuts ? ((T - W + 1):T) : (1:T)
        pnl = full_panel(length(rows))
        c = PO.forecast_location(ce, X)
        @test same(c, PO.forecast_location(inner, X[rows, :]))
        @test same(PO.forecast_location(ce, turned(X); dims = 2), c)
        for Z in (X_OUT, X_IN)
            cz = PO.forecast_location(ce, Z, PNL)
            @test same(cz, PO.forecast_location(inner, Z[rows, :], pnl))
            @test same(PO.forecast_location(ce, turned(Z), PNL; dims = 2), cz)
            # The asset that has a variance has a location.
            @test isfinite.(cz) == isfinite.(vec(var(ce, Z, PNL)))
        end
    end
    @test iszero(PO.forecast_location(geodesic(PRE), X))
    # Weights do not fold, so a weighted policy gives the weighted mean of each asset over its
    # own valid observations.
    function weighted_means(Z, w)
        # A cut of weights that store a range fails in `StatsBase`, so the cut is of the values.
        u = collect(w)
        return map(axes(Z, 2)) do j
            k = findall(isfinite, Z[:, j])
            return sum(u[k] .* Z[k, j]) / sum(u[k])
        end
    end
    Z = copy(X_IN)
    Z[.!AMSK] .= NaN
    c, cz = weighted_means(X_IN, WTS), weighted_means(Z, WTS)
    for ce in (WEIGHTED, processed(WEIGHTED), geodesic(WEIGHTED), correlation(WEIGHTED))
        @test same(PO.forecast_location(ce, X_IN), c)
        @test same(PO.forecast_location(ce, X_IN, PNL), c)
        @test same(PO.forecast_location(ce, X_IN; amsk = AMSK), cz)
        @test same(PO.forecast_location(ce, X_IN, PNL_GAPS), cz)
        @test same(PO.forecast_location(ce, turned(X_IN); dims = 2, amsk = turned(AMSK)),
                   cz)
    end
    iv = ImpliedVolatility(; ce = WEIGHTED, ppy = 252,
                           predictor = ImpliedVolatilityPremium())
    @test same(PO.forecast_location(iv, X; iv = IV, ivpa = 1.1), weighted_means(X, WTS))
    rows = (T - W + 1):T
    for ce in (windowed(WEIGHTED), WindowedCovariance(; ce = POLICY, w = WTS, window = W))
        @test same(PO.forecast_location(ce, X_IN), weighted_means(X_IN[rows, :], WTS[rows]))
        @test same(PO.forecast_location(ce, X_IN, PNL),
                   weighted_means(X_IN[rows, :], WTS[rows]))
    end
    # An asset whose observations have no weight has no mean, and a fit with no weight fails.
    w0 = pweights([zeros(30); ones(T - 30)])
    late = Covariance(; w = w0, cvg = CoveragePolicy())
    @test isfinite.(PO.forecast_location(late,
                                         [X[1:30, :]; X[31:T, 1:3] fill(NaN, T - 30)])) ==
          [true, true, true, false]
    @test_throws PO.SingularFitError PO.forecast_location(late,
                                                          [X[1:30, :];
                                                           fill(NaN, T - 30, N)])
    # The window reads no `mean` of the caller, and the inner estimator answers it.
    m = mean(X; dims = 1) .+ 0.001
    ce = WindowedCovariance(; ce = PLAIN, w = RampNoMean(), window = W)
    @test all(isfinite, cov(ce, X; mean = m))
    @test same(PO.forecast_location(ce, X; mean = m), vec(m))
    @test same(PO.forecast_location(ce, X, PNL; mean = m), vec(m))
    # The estimators that wrap the correlation of an inner one, or an estimator of the library.
    iv = ImpliedVolatility(; ce = PRE, ppy = 252, predictor = ImpliedVolatilityPremium())
    @test iszero(PO.forecast_location(iv, X; iv = IV, ivpa = 1.1))
    @test iszero(PO.forecast_location(iv, X, PNL; iv = IV, ivpa = 1.1))
    @test iszero(PO.forecast_location(GeneralCovariance(; ce = PRE), X))
    @test same(PO.forecast_location(GeneralCovariance(), X), vec(mean(X; dims = 1)))
    # The fold: the state is in the inner estimator, and a seed window drops the first rows.
    for inner in (EW, PRE, POLICY, REGIME, PLAIN)
        ref = PO.forecast_location(partial_fit!(inner, X))
        for wrap in (geodesic, lasso, thresholded)
            @test same(PO.forecast_location(partial_fit!(wrap(inner), X)), ref)
            @test_throws ArgumentError PO.forecast_location(wrap(inner))
        end
        seed = WindowedCovariance(; ce = inner, window = W, rule = SeedWindow())
        @test same(PO.forecast_location(partial_fit!(seed, X)),
                   PO.forecast_location(partial_fit!(inner, X[(T - W + 1):T, :])))
        @test_throws ArgumentError PO.forecast_location(seed)
    end
end

@testset "A forecast evaluation centres on the location of the wrapped estimator" begin
    rd = ReturnsResult(; nx = string.(1:N), X = X)
    cv = IndexWalkForward(40, 5)
    # With no repair and no shrinkage, the wrapper gives the matrix of its inner estimator, so
    # the two evaluations differ in the location alone.
    ce = GeodesicShrinkageCovariance(; ce = PRE, pdm = nothing, alpha = 0)
    @test isapprox(covariance_forecast_evaluation(ce, rd, cv).qlike,
                   covariance_forecast_evaluation(PRE, rd, cv).qlike; rtol = 1e-10)
    # A window as long as the training sample is the inner estimator.
    ce = WindowedCovariance(; ce = PRE, window = 40)
    @test isapprox(covariance_forecast_evaluation(ce, rd, cv).qlike,
                   covariance_forecast_evaluation(PRE, rd, cv).qlike; rtol = 1e-10)
    # A weighted policy has a location, so an evaluation of it runs.
    ce = Covariance(; w = pweights(range(0.5, 1.5; length = 40)), cvg = CoveragePolicy())
    @test all(isfinite, covariance_forecast_evaluation(ce, rd, cv).qlike)
end

@testset "A wrapper gives the matrix of its inner estimator over a panel with gaps" begin
    for inner in (AWARE..., PLAIN, windowed(EW), windowed(PLAIN)), Z in (X_OUT, X_IN),
        pnl in (PNL, PNL_GAPS)

        rho = cor(inner, Z, pnl)
        @test same(cov(correlation(inner), Z, pnl), rho)
        @test same(cor(correlation(inner), Z, pnl), rho)
        @test same(cov(correlation(inner), turned(Z), pnl; dims = 2), rho)
        # No shrinkage and no repair leave the matrix of the inner estimator.
        ce = GeodesicShrinkageCovariance(; ce = inner, pdm = nothing, alpha = 0)
        @test same(cov(ce, Z, pnl), cov(inner, Z, pnl))
        # The panel states the masks that a mask-aware estimator takes by keyword.
        if inner in AWARE
            kw = inner === REGIME ? (; emsk = pnl.emsk) : (;)
            @test same(cov(inner, Z, pnl), cov(inner, Z; amsk = pnl.amsk, kw...))
        end
    end
    # A regime window reads the estimation mask of its rows.
    rows = (T - W + 1):T
    @test same(vec(var(windowed(REGIME), X, PNL_GAPS)),
               diag(cov(REGIME, X[rows, :]; amsk = AMSK[rows, :], emsk = EMSK[rows, :])))
end

@testset "An estimator whose `cov` takes the matrix alone is a valid inner estimator" begin
    ref = cov(geodesic(PLAIN), X)
    for inner in (MatrixOnlyCov(), DeafCov())
        ce = geodesic(inner)
        @test same(cov(ce, X), ref)
        @test same(cov(ce, turned(X); dims = 2), ref)
        @test same(cor(ce, turned(X); dims = 2), cor(ce, X))
        @test same(cov(processed(inner), turned(X); dims = 2), cov(processed(PLAIN), X))
        @test same(cov(thresholded(inner), X), cov(thresholded(PLAIN), X))
        @test same(cov(thresholded(inner), turned(X); dims = 2), cov(thresholded(PLAIN), X))
    end
    # The panel route names `dims = 1` for the sample that it turned.
    ce = geodesic(DeafCov())
    @test same(cov(ce, X, PNL), ref)
    @test same(cov(ce, turned(X), PNL; dims = 2), ref)
    for wrap in (thresholded, blocks), verb in (cov, cor)
        @test same(verb(wrap(DeafCov()), turned(X), PNL; dims = 2), verb(wrap(PLAIN), X))
    end
    bl = covariance_blocks(blocks(PLAIN), X)
    @test bl == [1, 1, 2, 2]
    @test covariance_blocks(blocks(DeafCov()), turned(X), PNL; dims = 2) == bl
    @test size(cov(ce, turned(X_IN), PNL; dims = 2)) == (N, N)
end

@testset "A series with no panel reads the gaps as a series with one" begin
    for inner in (windowed(PLAIN), windowed(EW), EW, PLAIN), Z in (X, X_OUT, X_IN)
        for wrap in
            (identity, geodesic, correlation, processed, lasso, fulllasso, thresholded)
            ce = wrap(inner)
            vs = PO.variance_series(ce, Z, nothing)
            @test same(vs, PO.variance_series(ce, Z, PNL))
            @test same(PO.variance_series(ce, turned(Z), nothing; dims = 2), turned(vs))
        end
    end
    for ve in (SimpleVariance(), ExpWeightedVariance(; min_obs = 5)), Z in (X, X_OUT, X_IN)
        wv = WindowedVariance(; ve = ve, window = 20)
        vs = PO.variance_series(wv, Z, nothing)
        @test same(vs, PO.variance_series(wv, Z, PNL))
        @test same(vs[T, :], vec(var(wv, Z, nothing)))
        @test same(PO.variance_series(wv, turned(Z), nothing; dims = 2), turned(vs))
    end
    # An index window that starts late has no observation at the first rows, and one that ends
    # early keeps its last fit.
    for window in (collect(31:T), collect(1:30), [5, 9, 20, 21, 22, 40, 41, 42]),
        est in (WindowedVariance(; ve = SimpleVariance(), window = window),
                WindowedCovariance(; ce = PLAIN, window = window),
                WindowedCovariance(; ce = EW, window = window)), Z in (X, X_OUT, X_IN)

        vs = PO.variance_series(est, Z, nothing)
        @test same(vs, PO.variance_series(est, Z, PNL))
        @test same(vs[T, :], vec(var(est, Z, nothing)))
        @test all(isnan, vs[1:(first(window) - 1), :])
    end
    # A sample with no gap gives the series of the call with no panel argument.
    for est in (WindowedVariance(; ve = SimpleVariance(), window = 20),
                WindowedCovariance(; ce = PLAIN, window = collect(31:T)))
        @test isequal(PO.variance_series(est, X, nothing), PO.variance_series(est, X))
        @test_throws PO.IsNonFiniteError PO.variance_series(est, X_IN)
    end
    # A number type that no gap forces to change stays valid.
    R = rationalize.(round.(X; digits = 3))
    wr = WindowedVariance(; ve = SimpleVariance(; corrected = false), window = 20)
    @test PO.variance_series(wr, R[1:25, :], nothing)[25, :] == vec(var(wr, R[1:25, :]))
    # A gap drops its asset from the windows that hold it, and the series goes on.
    vs = PO.variance_series(geodesic(windowed(PLAIN)), X_OUT, nothing)
    @test all(isnan, vs[10:36, 2]) && all(isfinite, vs[37:T, 2])
    @test all(isfinite, vs[10:T, [1, 3, 4]])
end

@testset "A variance series reads a window of indices or a mask at the rows seen" begin
    Z = reshape([1.0, 2.0, 4.0, 8.0], 4, 1)
    # Row 3 holds one observation, which has no variance, and row 4 holds 4 and 8.
    for window in ([3, 4], Bool[0, 0, 1, 1], BitVector([0, 0, 1, 1])),
        ve in (WindowedVariance(; window = window), WindowedCovariance(; window = window),
               CorrelationCovariance(; ce = WindowedCovariance(; window = window)))

        vs = PO.variance_series(ve, Z)
        # A correlation has a unit variance, where it has one.
        @test all(isnan, vs[1:2])
        @test vs[4] ≈ (isa(ve, CorrelationCovariance) ? 1.0 : 8.0)
    end
    vs = PO.variance_series(WindowedVariance(; window = Bool[1, 0, 1, 1]), Z)
    # The variances of 1, of 1 and 4, and of 1, 4 and 8.
    @test isnan(vs[1]) && isnan(vs[2]) && vs[3] ≈ 4.5 && vs[4] ≈ 37 / 3
    # A window of a window: positions 2 and 3 of the last three observations.
    ce = WindowedCovariance(; ce = WindowedCovariance(; window = [2, 3]), window = 3)
    vs = PO.variance_series(ce, Z)
    @test isnan(vs[1]) && isnan(vs[2]) && vs[3] ≈ 2.0 && vs[4] ≈ 8.0
    # The location of a variance reads a window of its own, and the series names the rows with none.
    # Row 3 is the spread of 1, 2 and 4 about 4, and row 4 that of all four about 6.
    me = WindowedExpectedReturns(; window = [3, 4])
    for ve in (SimpleVariance(; me = me), Covariance(; me = me)),
        pnl in (nothing, AssetPanel(; amsk = trues(4, 1), emsk = trues(4, 1)))

        vs = PO.variance_series(ve, Z, pnl)
        @test all(isnan, vs[1:2]) && vs[3] ≈ 6.5 && vs[4] ≈ 49 / 3
    end
    # A given mean takes the place of that location, so each row has its fit.
    vs = PO.variance_series(SimpleVariance(; me = me), Z; mean = zeros(1, 1))
    @test vs[2] ≈ 5.0 && vs[3] ≈ 10.5
    # The last row is the batch fit, with the error of a window that goes past the sample.
    late = CorrelationCovariance(; ce = WindowedCovariance(; window = [3, 5]))
    @test_throws BoundsError var(late, Z)
    @test_throws BoundsError PO.variance_series(late, Z)
    @test_throws BoundsError PO.variance_series(WindowedVariance(; window = Bool[1, 1]), Z)
    # The rows with no observation hold `NaN`, which a `Rational` cannot.
    R = rationalize.(Z)
    me = WindowedExpectedReturns(; window = [2, 3])
    @test_throws ArgumentError PO.variance_series(SimpleVariance(; me = me), R)
    # An estimator with no such window comes back as it is, at no cost.
    est = geodesic(windowed(EW))
    @test PO.seen_windows(est, nothing, 3, 9) === est
    @test PO.index_window_fields(est) === ()
    PO.seen_windows(est, nothing, 3, 9)
    @test iszero(@allocated PO.seen_windows(est, nothing, 3, 9))

    # A location that the fit does not read leaves each row its value. `Covariance` centres at
    # its own `me`, and gives that centre to `ce`.
    unread = WindowedExpectedReturns(; window = [3, 4])
    for dev in (FullDeviation(), DownsideDeviation())
        vs = PO.variance_series(Covariance(; ce = Covariance(; me = unread),
                                           deviation = dev), X)
        @test same(vs, PO.variance_series(Covariance(; deviation = dev), X))
        @test all(isfinite, vs[2, :])
    end
    plain = GeneralCovariance(; ce = StatsBase.SimpleCovariance(; corrected = false))
    vs = PO.variance_series(Covariance(; ce = Covariance(; me = unread, ce = plain)), R)
    @test vs[1:2] == [0 // 1, 1 // 4]
    # The correlation of a rank covariance reads no location.
    for cor in (KendallCovariance, SpearmanCovariance)
        vs = PO.variance_series(CorrelationCovariance(;
                                                      ce = cor(;
                                                               ve = SimpleVariance(;
                                                                                   me = unread))),
                                X)
        @test all(isone, vs[3:T, :])
        # Its covariance takes the deviations of `ve`, which read one.
        vs = PO.variance_series(cor(; ve = SimpleVariance(; me = unread)), X)
        @test all(isnan, vs[1:2, :]) && all(isfinite, vs[3:T, :])
    end
    # A fixed centre of an S estimate is that of its start, and the start reads no `me` then.
    start = RobustStartS(; ce = MinimumCovarianceDeterminant(; me = unread))
    fixed = SCovariance(; me = MedianExpectedReturns(), alg = start)
    free = SCovariance(; alg = start)
    @test PO.seen_windows(fixed, nothing, 2, T) === fixed
    @test isnothing(PO.seen_windows(free, nothing, 2, T))
    @test PO.seen_windows(free, nothing, 2, T; mean = zeros(1, N)) === free
    own = SCovariance(; me = unread)
    @test isnothing(PO.seen_windows(own, nothing, 2, T))
    @test PO.seen_windows(own, nothing, 2, T; mean = zeros(1, N)) === own
    # `TylerCovariance` gives no `mean` to `ve`, which then reads its own `me`.
    late = WindowedExpectedReturns(; window = [3, 30])
    tyler(me) = TylerCovariance(; ve = SimpleVariance(; me = me), shr = TylerShrinkage())
    vs = PO.variance_series(tyler(late), X; mean = zeros(1, N))
    @test all(isnan, vs[1:2, :])
    for (t, rows) in ((15, [3]), (40, [3, 30]))
        me = WindowedExpectedReturns(; window = rows)
        @test vs[t, :] ≈ vec(var(tyler(me), X[1:t, :]; mean = zeros(1, N)))
    end
    # An index window out of order: the inner positions 1 and 2 are observations 4 and 1, so
    # row 3 holds observation 1 alone.
    ce(rows) = WindowedCovariance(;
                                  ce = Covariance(;
                                                  me = WindowedExpectedReturns(;
                                                                               window = rows)),
                                  window = [4, 1, 2])
    vs = PO.variance_series(ce([1, 2]), Z)
    # The mean is 1 over observations 1 and 2 at row 3, and 4.5 over the three at row 4.
    @test vs[2] ≈ vs[3] ≈ 1.0 && vs[4] ≈ sum(abs2, [8, 1, 2] .- 4.5) / 2
    @test PO.seen_positions([4, 1, 2], 1:2) == [2, 3]
    @test PO.seen_positions(Bool[0, 1, 1, 1], [2, 4]) == 1:2
    # Three windows deep. The sample of the middle window is observations 5, 2, 4 and 1.
    deep = WindowedExpectedReturns(; me = WindowedExpectedReturns(; window = [1, 3, 4]),
                                   window = [5, 2, 4, 1])
    seen = PO.seen_windows(deep, nothing, 4, 6)
    @test seen.window == [2, 4, 1] && seen.me.window == [2, 3]
    @test isnothing(PO.seen_windows(deep, nothing, 0, 6))

    mask = [t in 25:45 for t in 1:T]
    for window in (findall(mask), mask), inner in (PLAIN, EW),
        wrap in
        (identity, geodesic, correlation, processed, lasso, fulllasso, thresholded, blocks)

        ce = wrap(WindowedCovariance(; ce = inner, window = window))
        vs = PO.variance_series(ce, X)
        @test same(vs, PO.variance_series(ce, X, PNL))
        @test same(PO.variance_series(ce, turned(X); dims = 2), turned(vs))
        @test all(isnan, vs[1:24, :])
        for t in (30, 40, 50, T)
            rows = filter(<=(t), 25:45)
            ct = wrap(WindowedCovariance(; ce = inner, window = rows))
            @test same(vs[t, :], vec(var(ct, X[1:t, :])))
        end
    end
    # A gap inside the window leaves its asset out of each later row, by hand at row 40.
    Zg = copy(X)
    Zg[30, 2] = NaN
    vs = PO.variance_series(WindowedCovariance(; ce = PLAIN, window = mask), Zg, PNL)
    @test all(isnan, vs[30:T, 2])
    @test vs[40, 1] ≈ sum(abs2, X[25:40, 1] .- sum(X[25:40, 1]) / 16) / 15
end

# Two reviews each found a composition whose series wrote a `NaN` row for a fit with a value, so
# the test generates the compositions. The oracle is the definition of the series: row `t` is the
# fit of the rows `1` to `t`, with each index window cut to the positions that exist at row `t`.
# A window with no position there has no fit. A fit that does not read the window has its value,
# so the oracle gives that fit a position past the sample, which a fit that reads it refuses.
@testset "Each row of a variance series is the fit of that row (#3198)" begin
    rows, held = 14, 8
    Z = X[1:rows, 1:3]
    V = IV[1:rows, 1:3]
    at(rows) = WindowedExpectedReturns(; window = rows)
    centred(rows) = SimpleVariance(; me = at(rows))
    # The places of an index window in an estimator.
    places = (rows -> (; ve = WindowedVariance(; window = rows)),
              rows -> (; ve = centred(rows)), rows -> (; me = at(rows)),
              rows -> (; ce = WindowedCovariance(; window = rows)),
              rows -> (; ce = Covariance(; me = at(rows))))
    leaves = (KendallCovariance, LowerTailDependenceCovariance, MutualInformationCovariance,
              GerberCovariance, SmythBrobyCovariance, Covariance)
    # Each wrapper, with the number of rows that it gives to its inner estimator.
    windows = ce -> WindowedCovariance(; ce = ce, window = held)
    wraps = ((identity, rows), (windows, held),
             (ce -> PortfolioOptimisersCovariance(; ce = ce), rows),
             (ce -> Covariance(; ce = ce), rows),
             (ce -> GeneralCovariance(; ce = ce), rows),
             (ce -> GeodesicShrinkageCovariance(; ce = ce), rows),
             (ce -> ThresholdedCovariance(; ce = ce), rows),
             (ce -> windows(PortfolioOptimisersCovariance(; ce = ce)), held))
    readers = (identity, ce -> CorrelationCovariance(; ce = ce),
               ce -> ImpliedVolatility(; ce = ce, ppy = 252,
                                       predictor = ImpliedVolatilityPremium()))
    takes(leaf, slots) = all(k -> hasfield(leaf, k), keys(slots))
    kws(est, t) = isa(est, ImpliedVolatility) ? (; iv = V[1:t, :], ivpa = 1.1) : (;)
    value(est, t) = vec(var(est, Z[1:t, :]; kws(est, t)...))
    function expected(build, n, window, t)
        seen = filter(<=(min(t, n)), window)
        return try
            value(build(isempty(seen) ? [min(t, n) + 1] : seen), t)
        catch e
            isa(e, BoundsError) ? fill(NaN, 3) : rethrow()
        end
    end
    wrong = String[]
    checked = 0
    for leaf in leaves, place in places, (wrap, n) in wraps, read in readers
        takes(leaf, place([1])) || continue
        build = rows -> read(wrap(leaf(; place(rows)...)))
        window = [n - 4, n - 2]
        est = build(window)
        vs = PO.variance_series(est, Z; kws(est, rows)...)
        checked += 1
        if !all(t -> same(vs[t, :], expected(build, n, window, t)), 1:rows)
            push!(wrong, string(typeof(est)))
        end
    end
    @test isempty(wrong)
    @test checked == 360
    # A mean estimator over another one fits it also at the `mean` of a caller.
    build = rows -> Covariance(;
                               ce = SmythBrobyCovariance(;
                                                         me = ExcessExpectedReturns(;
                                                                                    me = at(rows))))
    vs = PO.variance_series(build([10, 12]), Z)
    @test all(t -> same(vs[t, :], expected(build, rows, [10, 12], t)), 1:rows)
    # The regression of a predictor fits short blocks of rows, and a window in it counts the
    # rows of one block, so no row of the series cuts it.
    block = ImpliedVolatilityRegression(; ve = WindowedVariance(; window = [3, 4]),
                                        window = 5)
    est = ImpliedVolatility(; ce = PLAIN, ppy = 252, predictor = block)
    @test PO.seen_windows(est, nothing, 2, T) === est
end

@testset "A mask that excludes no cell gives the bits of no mask" begin
    full = trues(T, N)
    part = copy(full)
    part[25:30, 4] .= false
    policies = [CoveragePolicy(; delist = alg)
                for alg in (DecayCoverage(), ResetCoverage(), ExpireCoverage(; after = 3))]
    covs = (EW, PRE, REGIME,
            RegimeAdjustedExpWeightedCovariance(; min_obs = 5, hac_lags = 2),
            (Covariance(; cvg = cvg) for cvg in policies)...,
            Covariance(; deviation = DownsideDeviation(), cvg = CoveragePolicy()), WEIGHTED)
    vars = (ExpWeightedVariance(; min_obs = 5),
            RegimeAdjustedExpWeightedVariance(; min_obs = 5),
            (SimpleVariance(; cvg = cvg) for cvg in policies)...)
    means = (ExpWeightedExpectedReturns(; min_obs = 5),
             (SimpleExpectedReturns(; cvg = cvg) for cvg in policies)...)
    for (verbs, ests) in (((cov, cor), covs), ((var, std), vars), ((mean,), means)),
        est in ests, verb in verbs, Z in (X, X_OUT, X_IN)

        ref = verb(est, Z)
        @test isequal(verb(est, Z; amsk = full), ref)
        @test isequal(verb(est, Z, PNL), ref)
        @test isequal(verb(est, turned(Z); dims = 2, amsk = turned(full)),
                      verb(est, turned(Z); dims = 2))
        # The size of the mask is still checked.
        @test_throws DimensionMismatch verb(est, Z; amsk = trues(T, N + 1))
        # A mask that excludes a cell is still read.
        @test !isequal(verb(est, Z; amsk = part), ref)
    end
    # The estimation mask alone. Only the regime-adjusted estimators read it.
    for (verb, est) in ((cov, covs[3]), (cov, covs[4]), (var, vars[2])),
        Z in (X, X_OUT, X_IN)

        @test isequal(verb(est, Z; emsk = full), verb(est, Z))
        @test_throws DimensionMismatch verb(est, Z; emsk = trues(T, N + 1))
    end
    # An online step from a state in which an asset is inactive.
    for est in (EW, REGIME, covs[4], POLICY, first(vars), first(means))
        a = partial_fit!(partial_fit(est, X[1:30, :]; amsk = part[1:30, :]), X[31:T, :])
        b = partial_fit!(partial_fit(est, X[1:30, :]; amsk = part[1:30, :]), X[31:T, :];
                         amsk = full[31:T, :])
        verb = est === first(means) ? mean : est === first(vars) ? var : cov
        @test isequal(verb(a), verb(b))
        if est in (REGIME, covs[4])
            c = partial_fit!(partial_fit(est, X[1:30, :]; amsk = part[1:30, :]), X[31:T, :];
                             emsk = full[31:T, :])
            @test isequal(cov(a), cov(c))
        end
    end
    @test isnothing(PO.excluding_mask(nothing)) && isnothing(PO.excluding_mask(full))
    @test PO.excluding_mask(part) === part
end

@testset "The other questions that a wrapper passes to its inner estimator" begin
    for wrap in (processed, correlation, geodesic, lasso, fulllasso, thresholded)
        @test PO.coverage_floor(wrap(Covariance(;
                                                cvg = CoveragePolicy(; min_coverage = 0.4)))) ==
              0.4
        @test isnothing(PO.coverage_floor(wrap(PLAIN)))
        # Each wrapper that keeps a history restarts it as its inner estimator does.
        for alg in (DecayCoverage(), ResetCoverage())
            inner = Covariance(; cvg = CoveragePolicy(; delist = alg))
            @test PO.restarts_history(wrap(inner)) == PO.restarts_history(inner)
        end
        # A refit of a block estimator resolves the window of the inner estimator one time, and
        # lowers its `min_obs` to the count that the rule asks for.
        ce, rows = PO.refit_estimator(wrap(windowed(ExpWeightedCovariance(; min_obs = 30))),
                                      1:T, CountOf(5))
        @test isnothing(ce.ce.window) && ce.ce.ce.min_obs == 5
        @test rows == (1:T)[PO.get_window(windowed(PLAIN).window, 1:T)]
        # The window of the inner estimator leaves the warm-up of the beta, or it does not. A
        # correlation has no variance to read, whatever its window is.
        @test_throws ArgumentError ExpWeightedResidualVolatility(; ce = wrap(PLAIN))
        if wrap === correlation
            @test_throws "PortfolioOptimisers.fits_correlation" ExpWeightedResidualVolatility(;
                                                                                              ce = wrap(EW))
        else
            @test ExpWeightedResidualVolatility(; ce = wrap(windowed(PLAIN))) isa
                  ExpWeightedResidualVolatility
        end
        # A robust inner estimator reads the row limit of a centre in the hull: three
        # observations of three assets are too few about their own mean.
        ce = Covariance(; ce = wrap(MinimumCovarianceDeterminant()))
        @test_throws DomainError cov(ce, X[1:3, 1:3])
        @test occursin("needs", PO.fit_rows_message(ce, X[1:3, 1:3]))
    end
    # The refusal of a correlation holds at each depth.
    for wrap in (processed, geodesic, windowed, lasso, thresholded, geodesic ∘ windowed,
                 x -> Covariance(; ce = GeneralCovariance(; ce = x)))
        @test PO.fits_correlation(wrap(correlation(EW))) && !PO.fits_correlation(wrap(EW))
        @test_throws "PortfolioOptimisers.fits_correlation" ExpWeightedResidualVolatility(;
                                                                                          ce = wrap(correlation(EW)))
        @test_throws "gives a correlation matrix" ExpWeightedVolatility(;
                                                                        ce = wrap(correlation(EW)))
        @test ExpWeightedVolatility(; ce = wrap(EW)) isa ExpWeightedVolatility
    end
    @test_throws "gives a correlation matrix" ExpWeightedDownsideVolatility(;
                                                                            ce = correlation(EW))
    # The variances of a correlation are all one, which is the reason of the refusal.
    vs = PO.variance_series(correlation(EW), X, PNL)
    @test all(v -> isnan(v) || v ≈ 1, vs) && any(isfinite, vs)
    # The share of a window is no share of the sample, so a windowed policy states no floor.
    @test isnothing(PO.coverage_floor(windowed(POLICY)))
    me = MedianExpectedReturns()
    w = pweights(range(0.5, 1.5; length = T))
    for wrap in (geodesic, lasso, thresholded)
        @test PO.standardisation_mean(wrap(Covariance(; me = me)), nothing) === me
        @test PO.standardisation_mean(wrap(EW), w).w === w
    end
end

const PREMIUM = ImpliedVolatilityPremium()
implied(ce) = ImpliedVolatility(; ce = ce, ppy = 252, predictor = PREMIUM)
# The assets that a plain estimator covers when asset 3 has a gap.
const KEEP = [1, 2, 4]

@testset "A series cuts each keyword to the rows and the assets of its fit" begin
    IVG = copy(IV)
    IVG[40, 1] = NaN
    rows = (2, 39, 40, 49, 50, T)
    for ce in
        (implied(PLAIN), Covariance(; ce = implied(PLAIN)), processed(implied(PLAIN)),
         lasso(implied(PLAIN)), fulllasso(implied(PLAIN)), thresholded(implied(PLAIN))),
        ivpa in (1.1, [1.1, 1.2, 1.3, 1.4])

        vs = PO.variance_series(ce, X_IN, PNL; iv = IVG, ivpa = ivpa)
        for t in rows
            v = vec(var(ce, X_IN[1:t, :], full_panel(t); iv = IVG[1:t, :], ivpa = ivpa))
            @test same(vs[t, :], v)
            # The gap of the surface takes asset 1 out, and the gap of the returns asset 3.
            @test isfinite.(v) == [t < 40, true, t < 50, true]
        end
        @test same(PO.variance_series(ce, turned(X_IN), PNL; dims = 2, iv = turned(IVG),
                                      ivpa = ivpa), turned(vs))
    end
    # An estimator that reads no surface keeps the asset, with the surface in the call.
    @test isequal(PO.variance_series(PLAIN, X_IN, PNL; iv = IVG),
                  PO.variance_series(PLAIN, X_IN, PNL))
    # The keyword `amsk` takes the place of the mask of the panel, as in one fit.
    for ce in (PLAIN, POLICY), pnl in (nothing, PNL)
        vs = PO.variance_series(ce, X_IN, pnl; amsk = AMSK)
        @test isequal(vs, PO.variance_series(ce, X_IN, PNL_GAPS))
        @test same(vs[T, :], vec(var(ce, X_IN, pnl; amsk = AMSK)))
        @test isequal(vs, PO.variance_series(ce, X_IN, pnl; amsk = nothing)) == false
    end
    # A fixed centre holds one value for each asset, and has no row to cut.
    m = mean(X; dims = 1) .+ 0.001
    vs = PO.variance_series(PLAIN, X_IN, PNL; mean = m)
    for t in (2, 49, 50, T)
        @test same(vs[t, :], vec(var(PLAIN, X_IN[1:t, :], full_panel(t); mean = m)))
    end
    @test isnan(vs[T, 3])
    @test same(vs[T, KEEP], vec(var(PLAIN, X[:, KEEP]; mean = m[:, KEEP])))
end

@testset "A keyword with other rows than the returns is refused before a cut" begin
    longer(A) = vcat(A, A[1:10, :])
    shorter(A) = A[1:50, :]
    kw(iv) = (; iv = iv, ivpa = 1.1)
    for cut in (longer, shorter)
        iv, A = cut(IV), cut(AMSK)
        for ce in (implied(PLAIN), windowed(implied(PLAIN)), geodesic(implied(PLAIN)),
                   processed(implied(PLAIN)), lasso(implied(PLAIN)), fulllasso(implied(PLAIN)),
                   thresholded(implied(PLAIN)))
            @test_throws DimensionMismatch PO.variance_series(ce, X; kw(iv)...)
            @test_throws DimensionMismatch PO.variance_series(ce, X, PNL; kw(iv)...)
            @test_throws DimensionMismatch PO.variance_series(ce, turned(X), PNL; dims = 2,
                                                              kw(turned(iv))...)
        end
        for ce in (PLAIN, POLICY, processed(EW), processed(PLAIN), windowed(EW)),
            pnl in (nothing, PNL)

            @test_throws DimensionMismatch PO.variance_series(ce, X, pnl; amsk = A)
        end
        @test_throws DimensionMismatch PO.variance_series(processed(EW), X; amsk = A)
        # One windowed fit cuts its keywords in the same way.
        @test_throws "the keyword `iv`" cov(windowed(implied(PLAIN)), X; kw(iv)...)
        @test_throws "the keyword `amsk`" cov(windowed(EW), X; amsk = A)
        @test_throws "the keyword `amsk`" cov(windowed(EW), turned(X); dims = 2,
                                              amsk = turned(A))
        seeded = WindowedCovariance(; ce = EW, window = W, rule = SeedWindow())
        @test_throws "the keyword `amsk`" PO.partial_fit!(seeded, X; amsk = A)
    end
    # A window that keeps each row pairs no rows, so the fit answers as its inner estimator.
    A = longer(AMSK)
    whole = WindowedCovariance(; ce = PLAIN, window = nothing)
    @test isequal(cov(whole, X, PNL; amsk = A), cov(PLAIN, X, PNL; amsk = A))
    @test isequal(cov(whole, X, full_panel(T + 10)), cov(PLAIN, X, full_panel(T + 10)))
    # A window cuts the rows of the panel by position too.
    for t in (T - 10, T + 10)
        pnl = full_panel(t)
        for ce in (windowed(EW), windowed(PLAIN)), verb in (cov, cor, var, std)
            @test_throws "the Asset Panel holds one row" verb(ce, X, pnl)
            @test_throws "the Asset Panel holds one row" verb(ce, turned(X), pnl; dims = 2)
        end
        @test_throws "the Asset Panel holds one row" PO.forecast_location(windowed(EW), X,
                                                                          pnl)
        @test_throws "the Asset Panel holds one row" mean(WindowedExpectedReturns(;
                                                                                  me = ExpWeightedExpectedReturns(),
                                                                                  window = W),
                                                          X, pnl)
        @test_throws "the Asset Panel holds one row" PO.fits_a_variance(windowed(EW), X,
                                                                        pnl)
        # Each row of a series cuts the panel, and a keyword mask does not replace the
        # estimation mask of the panel.
        msg = "the Asset Panel holds one row"
        for ce in (windowed(EW), windowed(PLAIN), WindowedVariance(; window = W),
                   WindowedVariance(; ve = ExpWeightedVariance(; min_obs = 5), window = W),
                   processed(windowed(EW)))
            @test_throws msg PO.variance_series(ce, X, pnl; amsk = AMSK)
            @test_throws msg PO.variance_series(ce, turned(X), pnl; dims = 2,
                                                amsk = turned(AMSK))
        end
        for ce in (windowed(EW), windowed(PLAIN), WindowedVariance(; window = W))
            @test_throws msg PO.variance_series(ce, X, pnl)
        end
        @test_throws msg PO.variance_series(geodesic(REGIME), X, pnl; amsk = AMSK)
        # The functions that cut the panel beside the fit.
        me = WindowedExpectedReturns(; me = ExpWeightedExpectedReturns(), window = W)
        @test_throws msg PO.mean_with_count(me, X, pnl)
        @test_throws msg PO.pin_prior_choice(WindowedExpectedReturns(; me = PendingMean(),
                                                                     window = W), X,
                                             nothing, nothing, pnl)
        smp = PO.GraphicalLassoSample(X, (pnl,), (;))
        @test_throws msg PO.graphical_lasso_window(windowed(EW), smp)
    end
    # A static panel has no rows.
    static = AssetPanel(; pf = [NumericPanelField(; name = "size", vals = collect(1.0:N))])
    @test isnothing(PO.assert_panel_rows(static, X, 1))
    # A vector `ts` or `E` has one entry for each observation.
    for k in (:ts, :E)
        @test isnothing(PO.assert_keyword_rows(X, 1; k => 1:T))
        @test isnothing(PO.assert_keyword_rows(turned(X), 2; k => 1:T))
        @test_throws "the keyword `$k`" PO.assert_keyword_rows(X, 1; k => 1:(T + 1))
    end
    @test_throws "the keyword `E`" PO.assert_keyword_rows(X, 1; E = zeros(T - 1, 2))
    # The Scenario Cap keeps the last rows of the returns, of the panel and of each keyword.
    # The low order fit of a plain estimator accepts another number of rows, and cuts none.
    capped = HighOrderPriorEstimator(;
                                     pe = EntropyPoolingPrior(;
                                                              pe = EmpiricalPrior(;
                                                                                  max_scenarios = 40)))
    for cut in (longer, shorter)
        for (k, v) in (:amsk => cut(AMSK), :iv => cut(IV), :groups => cut(ones(Int, T, N)))
            @test_throws "the keyword `$k`" prior(capped, X; k => v)
        end
        pnl = AssetPanel(; amsk = cut(AMSK), emsk = cut(AMSK))
        @test_throws "the Asset Panel holds one row" prior(capped, X, nothing, pnl)
    end
    # A vector of codes and a scalar have no rows, and a keyword of the right size passes.
    @test isnothing(PO.assert_keyword_rows(X, 1; groups = [1, 1, 2, 3], iv = IV, ivpa = 1.1,
                                           amsk = nothing))
    @test_throws "the keyword `groups`" PO.assert_keyword_rows(X, 1;
                                                               groups = ones(Int, 70, N))
    # The series that folds reads a mask of the caller in the place of the one of the panel.
    for ce in (processed(EW), processed(REGIME))
        kws = (; amsk = AMSK, emsk = EMSK)
        vs = PO.variance_series(ce, X_IN, PNL_GAPS)
        @test isequal(PO.variance_series(ce, X_IN, PNL; kws...), vs)
        @test isequal(PO.variance_series(ce, turned(X_IN), PNL; dims = 2,
                                         map(turned, kws)...), turned(vs))
        @test !isequal(PO.variance_series(ce, X_IN, PNL), vs)
    end
end

@testset "One fit over a panel cuts the centre and the estimation mask to its assets" begin
    m = mean(X; dims = 1) .+ 0.001
    kw = (; iv = IV, ivpa = [1.1, 1.2, 1.3, 1.4])
    kc = (; iv = IV[:, KEEP], ivpa = [1.1, 1.2, 1.4])
    for (ce, ka, kb) in
        ((PLAIN, (;), (;)), (GeneralCovariance(), (;), (;)), (GerberCovariance(), (;), (;)),
         (implied(PLAIN), kw, kc)), verb in (cov, cor, var, std)

        ref = verb(ce, X[:, KEEP]; mean = m[:, KEEP], kb...)
        val = verb(ce, X_IN, PNL; mean = m, ka...)
        mat = verb in (cov, cor)
        @test same(mat ? val[KEEP, KEEP] : val[:, KEEP], ref)
        @test all(isnan, val[:, 3])
        kt = haskey(ka, :iv) ? merge(ka, (; iv = turned(ka.iv))) : ka
        @test same(verb(ce, turned(X_IN), PNL; dims = 2, mean = turned(m), kt...),
                   mat ? val : turned(val))
    end
    sk, V = coskewness(Coskewness(), X_IN, PNL; mean = m)
    skr, Vr = coskewness(Coskewness(), X[:, KEEP]; mean = m[:, KEEP])
    msk = BitVector([1, 1, 0, 1])
    idx = PO.coverage_pair_index(msk)
    @test same(sk[KEEP, idx], skr) && same(V[KEEP, KEEP], Vr)
    kt = cokurtosis(Cokurtosis(), X_IN, PNL; mean = m)
    @test same(kt[idx, idx], cokurtosis(Cokurtosis(), X[:, KEEP]; mean = m[:, KEEP]))
    # A mask-aware estimator inside a reduced fit reads the estimation mask of its assets.
    for ce in (implied(REGIME), implied(EstimatedRowsCor()))
        C = cor(ce, X_IN, PNL; emsk = EMSK, kw...)
        @test all(isfinite, C[KEEP, KEEP])
        @test same(C[KEEP, KEEP], cor(ce, X[:, KEEP]; emsk = EMSK[:, KEEP], kc...))
        # The mask moves the correlation of the second estimator, so its comparison sees a
        # cut to other columns. It moves no correlation of the first one.
        @test same(C, cor(ce, X_IN, PNL; kw...)) == (ce.ce === REGIME)
    end
end

@testset "An implied volatility gives no variance to an asset with no correlation" begin
    # Asset 2 has constant returns, so its correlation is not defined, and its implied
    # volatility is finite.
    Z = copy(X)
    Z[:, 2] .= 0.0005
    live = [1, 3, 4]
    kw = (; iv = IV, ivpa = 1.1)
    kl = (; iv = IV[:, live], ivpa = 1.1)
    for ce in (implied(PLAIN), processed(implied(PLAIN)), geodesic(implied(PLAIN)),
               windowed(implied(PLAIN)), lasso(implied(PLAIN)), fulllasso(implied(PLAIN)),
               thresholded(implied(PLAIN))), a in ((), (PNL,))

        C = cov(ce, Z, a...; kw...)
        @test all(isnan, C[2, :]) && all(isnan, C[:, 2])
        @test same(C[live, live], cov(ce, Z[:, live]; kl...))
        @test same(vec(var(ce, Z, a...; kw...)), diag(C))
        # A sample of one row defines no correlation, so the first row of a series is `NaN`,
        # and the row of asset 2 stays `NaN`.
        @test all(isnan, cov(ce, Z[1:1, :]; iv = IV[1:1, :], ivpa = 1.1))
        vs = PO.variance_series(ce, Z, a...; kw...)
        @test all(isnan, vs[1, :]) && all(isnan, vs[:, 2])
        @test all(isfinite, vs[2:T, live]) && same(vs[T, :], diag(C))
    end
    # The early rows of a mask-aware inner estimator have no correlation either.
    vs = PO.variance_series(processed(implied(EW)), X, PNL; kw...)
    @test all(isnan, vs[1:4, :]) && all(isfinite, vs[5:T, :])
    # A volatility of zero is a variance of zero whatever the correlation is.
    iv = copy(IV)
    iv[T, 2] = 0
    @test iszero(var(implied(PLAIN), Z; iv = iv, ivpa = 1.1)[2])
    @test all(iszero, cov(processed(implied(PLAIN)), Z; iv = iv, ivpa = 1.1)[2, :])
    # A correlation that every asset has gives the bits of `StatsBase`.
    R = cor(X)
    @test PO.implied_covariance!(copy(R), IV[T, :]) == StatsBase.cor2cov!(copy(R), IV[T, :])
end

@testset "A robust fit and a prior turn their keywords with the sample" begin
    me = ExpWeightedExpectedReturns(; min_obs = 5)
    for ce in
        (TylerCovariance(; me = me), TylerCovariance(; ve = REGIME), SCovariance(; me = me),
         MMCovariance(; s = SCovariance(; me = me)),
         MinimumCovarianceDeterminant(; me = me))
        C = cov(ce, X; amsk = AMSK)
        @test same(cov(ce, turned(X); dims = 2, amsk = turned(AMSK)), C)
        # The estimator reads the mask, so the comparison above is not vacuous.
        @test !same(cov(ce, X), C)
    end
    nx, nf = ["a", "b", "c", "d"], ["f", "g"]
    F = X[:, 1:2] .+ 0.001 .* randn(StableRNG(3042), T, 2)
    sets = UniverseSets(; dict = Dict("nx" => nx, "nf" => nf))
    a_views = LinearConstraintEstimator(; val = ["a == 0.001"])
    f_views = LinearConstraintEstimator(; val = ["f == 0.001"])
    ivp = EmpiricalPrior(; ce = processed(implied(PLAIN)))
    masked = EmpiricalPrior(; me = me, ce = EW)
    fp = FactorPrior(; pe = EmpiricalPrior())
    kw_iv = (; iv = IV, ivpa = 1.1)
    kw_am = (; amsk = AMSK)
    kt(kw) = map(x -> isa(x, AbstractMatrix) ? turned(x) : x, kw)
    bl(pe) = BlackLittermanPrior(; pe = pe, sets = sets, views = a_views)
    abl = AugmentedBlackLittermanPrior(; a_pe = ivp, f_pe = EmpiricalPrior(), sets = sets,
                                       a_views = a_views, f_views = f_views)
    bbl = BayesianBlackLittermanPrior(; pe = fp, sets = sets, views = f_views)
    masks = (; amsk = AMSK, emsk = EMSK)
    regime = EmpiricalPrior(; me = me, ce = REGIME)
    @test !same(prior(regime, X; masks...).sigma, prior(regime, X; kw_am...).sigma)
    for (pe, kw) in ((masked, kw_am), (ivp, kw_iv), (regime, masks), (bl(regime), masks),
                     (EmpiricalPrior(; me = me, ce = EW, horizon = 5), kw_am),
                     (HighOrderPriorEstimator(; pe = ivp), kw_iv), (bl(ivp), kw_iv), (abl, kw_iv),
                     (bbl, kw_am), (MeucciEntropyPoolingPrior(; pe = ivp), kw_iv),
                     (EntropyPoolingPrior(; pe = ivp), kw_iv),
                     (OpinionPoolingPrior(; pes = [EntropyPoolingPrior(; pe = ivp)], pe = ivp), kw_iv),
                     (HighOrderFactorPriorEstimator(; pe = fp), kw_am))
        a = prior(pe, X, F; kw...)
        b = prior(pe, turned(X), turned(F); dims = 2, kt(kw)...)
        @test same(b.mu, a.mu) && same(b.sigma, a.sigma)
        @test any(isfinite, a.mu) && any(isfinite, a.sigma)
    end
    # With as many observations as assets no size check tells the two axes apart, so a keyword
    # that keeps its axes gives another number with no message.
    Xs = 0.01 .* randn(StableRNG(3145), 12, 12)
    As = trues(12, 12)
    As[1:3, 2] .= false
    Es = copy(As)
    Es[8:10, 5] .= false
    IVs = 0.2 .+ 0.01 .* abs.(randn(StableRNG(3146), 12, 12))
    # The estimation mask enters the regime alone. The default warm-up of the regime is longer than
    # this sample, and the bounds of the multiplier could hide the mask, so both are off here.
    square = EmpiricalPrior(; me = me,
                            ce = RegimeAdjustedExpWeightedCovariance(; min_obs = 5,
                                                                     regime_min_obs = 1,
                                                                     regime_mult_bounds = nothing))
    for (pe, kw, k) in ((EmpiricalPrior(; me = me, ce = EW), (; amsk = As), :amsk),
                        (square, (; amsk = As, emsk = Es), :emsk),
                        (EmpiricalPrior(; me = me, ce = EW, horizon = 5), (; amsk = As), :amsk),
                        (EmpiricalPrior(; ce = implied(PLAIN)), (; iv = IVs, ivpa = 1.1), :iv))
        a = prior(pe, Xs; kw...)
        b = prior(pe, turned(Xs); dims = 2, kt(kw)...)
        @test same(b.mu, a.mu) && same(b.sigma, a.sigma)
        # The number that a keyword with the axes swapped gives.
        swapped = k === :emsk ? turned(kw[k]) .& As : turned(kw[k])
        c = prior(pe, Xs; merge(kw, NamedTuple{(k,)}((swapped,)))...)
        @test !same(c.sigma, a.sigma)
    end
    # The keywords describe the assets, so the co-moments of the factors read none of them. With
    # as many factors as assets no size check tells the two axes apart.
    Fn = 0.5 .* X .+ 0.01 .* randn(StableRNG(30420), T, N)
    kte, ske = Cokurtosis(; cvg = CoveragePolicy()), Coskewness(; cvg = CoveragePolicy())
    h = prior(HighOrderFactorPriorEstimator(; pe = fp, kte = kte, ske = ske), X, Fn;
              kw_am...)
    @test same(h.f_pr.kt, cokurtosis(kte, Fn)) && same(h.f_pr.sk, coskewness(ske, Fn)[1])
    @test !same(h.f_pr.kt, cokurtosis(kte, Fn; kw_am...))
    @test any(isfinite, h.kt) && any(isfinite, h.sk)
    # Asset 4 is active at each scenario, so its co-moments are finite. A mask of the caller
    # takes the cut of the scenarios, as the one of the panel does.
    pc = EntropyPoolingPrior(; pe = EmpiricalPrior(; me = me, ce = EW, max_scenarios = 40))
    for cvg in (nothing, CoveragePolicy())
        ho = HighOrderPriorEstimator(; pe = pc, kte = Cokurtosis(; cvg = cvg),
                                     ske = Coskewness(; cvg = cvg))
        a = prior(ho, X; kw_am...)
        b = prior(ho, X, nothing, AssetPanel(; amsk = AMSK, emsk = AMSK))
        @test length(a.pr.w) == 40 && all(isfinite, a.kt) && all(isfinite, a.sk)
        @test same(a.kt, b.kt) && same(a.sk, b.sk) && same(a.V, b.V)
        @test same(prior(ho, turned(X); dims = 2, kt(kw_am)...).kt, a.kt)
    end
    # The fold of a prior turns its mask too.
    pe = EmpiricalPrior(; me = me, ce = EW)
    a = prior(partial_fit!(pe, X; amsk = AMSK))
    b = prior(partial_fit!(pe, turned(X); dims = 2, amsk = turned(AMSK)))
    @test same(b.mu, a.mu) && same(b.sigma, a.sigma)
    # The observed series of a cross-sectional prior turn in a prior that wraps it.
    @test PO.dims_oriented_keywords(2; E = F) == (; E = turned(F))
end
