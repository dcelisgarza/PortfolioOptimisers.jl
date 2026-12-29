#=
The online arm of a covariance forecast evaluation against its batch arm, for each pair of a `me`
and a `ce` that a prior can hold, by whether each of them folds.

A bare `EmpiricalPrior` in the online arm folds each member that folds, and it refits each other
member over the rows that it carries. The two reads take different keywords. Issue #3187 gives the
matrix and the location of a robust estimator one fit through a keyword, so the four pairs of
(folds, does not fold) are four routes. The batch arm fits each member on the same rows, so it
gives the expected values. The testset of the formulas takes them from the data.

| `me` | `ce` |
| --- | --- |
| folds: `SimpleExpectedReturns`, `ExpWeightedExpectedReturns`, `PriorExpectedReturns` | folds: the default, `Covariance`, `ExpWeightedCovariance`, `RegimeAdjustedExpWeightedCovariance`, `GeodesicShrinkageCovariance`, `ThresholdedCovariance`, `GraphicalLassoCovariance` |
| does not fold: `RobustExpectedReturns`, `ShrunkExpectedReturns` over it, `MedianExpectedReturns` | does not fold: a robust estimator, bare and wrapped, `Covariance` over a robust `me`, `GerberCovariance` over a robust `ve`, the semi-covariance, an estimator of StatsBase |
=#
using Test, PortfolioOptimisers, Statistics, LinearAlgebra, StableRNGs, StatsBase
const FP = PortfolioOptimisers

const FP_X = let X = 0.01 .* randn(StableRNG(31875), 180, 3) .+ 0.001
    X[1:6, :] .+= 0.1
    X
end
const FP_RD = ReturnsResult(; nx = ["a", "b", "c"], X = FP_X)
# Three steps, whose windows end at the rows 120, 140 and 160.
const FP_BATCH = IndexWalkForward(120, 20; expand_train = true)
const FP_ONLINE = OnlineIndexWalkForward(120, 20)

# A robust estimator that counts its fits: the column medians and the scatter about them.
struct PairRobust <: FP.AbstractRobustCovarianceEstimator
    fits::Base.RefValue{Int}
end
PairRobust() = PairRobust(Ref(0))
function StatsBase.fit(ce::PairRobust, X::FP.MatNum; dims::Int = 1, mean = nothing,
                       kwargs...)
    ce.fits[] += 1
    X = isone(dims) ? X : permutedims(X)
    n = size(X, 1)
    mu = isnothing(mean) ? [median(view(X, :, j)) for j in axes(X, 2)] : vec(mean)
    return FP.RobustCovarianceResult(; mu = mu, sigma = (X .- mu')' * (X .- mu') ./ n,
                                     d2 = ones(n), w = ones(n), outliers = falses(n),
                                     intensity = nothing)
end
pair_same(a, b; rtol = 1e-8) = isapprox(a, b; rtol = rtol, nans = true)
function pair_arms(est, online = est)
    batch = covariance_forecast_evaluation(est, FP_RD, FP_BATCH; store_forecasts = true)
    return batch,
           covariance_forecast_evaluation(online, FP_RD, FP_ONLINE; store_forecasts = true)
end
function test_pair(est, online = est; rtol = 1e-8)
    batch, on = pair_arms(est, online)
    @test on.n_valid == batch.n_valid
    @test last(on.n_valid) == 3
    for k in 1:3
        @test pair_same(on.sigma[k], batch.sigma[k]; rtol = rtol)
        @test pair_same(on.location[k], batch.location[k]; rtol = rtol)
    end
    @test pair_same(on.mahalanobis_ratio, batch.mahalanobis_ratio; rtol = 10 * rtol)
    return nothing
end

fp_robust_me(ce = PairRobust()) = RobustExpectedReturns(; ce = ce)
fp_robust_centre() = Covariance(; me = fp_robust_me())
const FP_ME = (; simple = SimpleExpectedReturns(),
               exp_weighted = ExpWeightedExpectedReturns(), robust = fp_robust_me(),
               shrunk_robust = ShrunkExpectedReturns(; me = fp_robust_me()))
const FP_CE = (; default = PortfolioOptimisersCovariance(),
               exp_weighted = ExpWeightedCovariance(), robust = PairRobust(),
               robust_centre = fp_robust_centre())

@testset "The pairs hold the members that fold and those that do not (#3187)" begin
    folds(x) = FP.supports_partial_fit(x)
    @test map(folds, FP_ME) ==
          (; simple = true, exp_weighted = true, robust = false, shrunk_robust = false)
    @test map(folds, FP_CE) ==
          (; default = true, exp_weighted = true, robust = false, robust_centre = false)
end

@testset "A bare prior, me = $m, ce = $c, horizon = $h (#3187)" for m in keys(FP_ME),
                                                                    c in keys(FP_CE),
                                                                    h in (nothing, 5)

    test_pair(EmpiricalPrior(; me = FP_ME[m], ce = FP_CE[c], horizon = h))
end

@testset "A bare prior over each other family of `ce` (#3187)" begin
    centred = SimpleVariance(; me = fp_robust_me())
    for (ce, folds) in ((Covariance(), true), (GeneralCovariance(), true),
                        (RegimeAdjustedExpWeightedCovariance(), true),
                        (GeodesicShrinkageCovariance(; ce = Covariance()), true),
                        (ThresholdedCovariance(), true),
                        (GraphicalLassoCovariance(; strength = FixedStrength(; gamma = 0.01)), true),
                        (PortfolioOptimisersCovariance(; ce = PairRobust()), false),
                        (GeodesicShrinkageCovariance(; ce = PairRobust()), false),
                        (ThresholdedCovariance(; ce = PairRobust()), false),
                        (PortfolioOptimisersCovariance(; ce = fp_robust_centre()), false),
                        (GerberCovariance(; ve = centred), false),
                        (Covariance(; deviation = DownsideDeviation()), false),
                        (StatsBase.SimpleCovariance(; corrected = true), false))
        @test FP.supports_partial_fit(ce) == folds
        rtol = isa(ce, GraphicalLassoCovariance) ? 1e-6 : 1e-8
        for me in (FP_ME.simple, FP_ME.robust)
            test_pair(EmpiricalPrior(; me = me, ce = ce); rtol = rtol)
        end
    end
end

@testset "A bare prior over each other family of `me` (#3187)" begin
    robust_prior = EmpiricalPrior(; me = fp_robust_me())
    for (me, folds) in
        ((PriorExpectedReturns(; pe = EmpiricalPrior(), step_rule = FoldOnStep()), true),
         (PriorExpectedReturns(; pe = robust_prior), false),
         (PriorExpectedReturns(; pe = robust_prior, step_rule = FoldOnStep()), true),
         (MedianExpectedReturns(), false),
         (ExcessExpectedReturns(; me = fp_robust_me(), rf = 1e-4), false))
        @test FP.supports_partial_fit(me) == folds
        for ce in (FP_CE.default, FP_CE.robust)
            test_pair(EmpiricalPrior(; me = me, ce = ce))
        end
    end
    # The same `me` as the centre of the covariance, which then does not fold.
    test_pair(EmpiricalPrior(;
                             ce = Covariance(;
                                             me = PriorExpectedReturns(; pe = robust_prior))))
end

@testset "The pairs in another prior and in a buffer (#3187)" begin
    for me in (FP_ME.simple, FP_ME.robust), ce in (FP_CE.default, FP_CE.robust),
        h in (nothing, 5)

        pe = EmpiricalPrior(; me = me, ce = ce, horizon = h)
        test_pair(HighOrderPriorEstimator(; pe = pe))
        # The buffer refits the whole prior.
        test_pair(pe, FP.Online(pe; max_history = 180))
    end
end

@testset "The pairs have the values of the data (#3187)" begin
    for folds in (true, false)
        mean_of(ce) = folds ? SimpleExpectedReturns() : fp_robust_me(ce)
        ce = PairRobust()
        # A `ce` that folds is about the sample mean, whatever `me` is.
        for res in pair_arms(EmpiricalPrior(; me = mean_of(ce), ce = Covariance())),
            k in 1:3

            X = FP_X[1:(100 + 20k), :]
            @test res.location[k] ≈ vec(sum(X; dims = 1)) ./ size(X, 1)
            @test res.sigma[k] ≈ cov(X)
        end
        # One fit for each step of each arm, for `me` alone.
        @test ce.fits[] == (folds ? 0 : 6)
        # A robust `ce` is about its medians, and one fit gives them, `me` and the matrix.
        ce = PairRobust()
        for res in pair_arms(EmpiricalPrior(; me = mean_of(ce), ce = ce)), k in 1:3
            X = FP_X[1:(100 + 20k), :]
            c = vec(median(X; dims = 1))
            @test res.location[k] ≈ c
            @test res.sigma[k] ≈ (X .- c')' * (X .- c') ./ size(X, 1)
        end
        @test ce.fits[] == 6
    end
end

@testset "A step in the warm-up of `me` is unscored in the two arms (#3187)" begin
    # The mean needs 130 observations, and the first window has 120.
    me = ExpWeightedExpectedReturns(; min_obs = 130)
    for ce in (FP_CE.default, FP_CE.robust), h in (nothing, 5)
        pe = EmpiricalPrior(; me = me, ce = ce, horizon = h)
        for res in pair_arms(pe)
            @test res.n_valid == [0, 3, 3]
        end
    end
end
