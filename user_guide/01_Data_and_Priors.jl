#=
```@meta
Description = "Turn prices into returns with prices_to_returns, and returns into a prior with prior, which gives the expected returns and covariance most optimisers use."
```

# [Data and priors](@id user-guide-data-and-priors)

The first stage turns prices into a prior, which holds the expected returns vector and the
covariance matrix that most optimisers use. Two calls cover the common path,
[`prices_to_returns`](@ref) and [`prior`](@ref). For the other moment estimators and the priors that
take views, see the
[moments and priors examples](@ref example-expected-returns-estimation).
=#

using PortfolioOptimisers, CSV, TimeSeries, DataFrames, PrettyTables, LinearAlgebra,
      StatsPlots

resfmt = (v, i, j) -> begin
    return if j == 1
        v
    else
        isa(v, AbstractFloat) ? "$(round(v*100, digits=3)) %" : v
    end
end;

#=
## 1. Prices to returns

Market data usually arrives as prices, and an optimiser needs returns.
[`prices_to_returns`](@ref) converts a `TimeArray` of prices into a [`ReturnsResult`](@ref) that
holds the asset names `nx` and the return matrix `X`. Before it converts its inputs, it checks
that their names, dates and shapes match.

A real price table has gaps. An asset that lists or delists inside the sample has no price before
or after it trades, a halted asset has no quotes, and two exchanges close on different holidays.
[`price_ingestion`](@ref) reads the first and the last quote of each asset, its listing span.
The conversion keeps every gap in the returns, and it returns an [`AssetPanel`](@ref) on
`rd.pnl` that states which assets have data on each date. A table with no gap gives
`rd.pnl === nothing`, because every asset has data on every date. To fill a gap inside the listing span,
use [`PriceGapFill`](@ref). To drop the assets or the dates with too much missing data, use
[`MissingDataFilter`](@ref). To find the prices that jump, such as an unrecorded split, use
[`price_jumps`](@ref), and to drop those assets, use [`PriceJumpFilter`](@ref). The page
[Data preprocessing and the ingestion layer](@ref example-data-preprocessing-and-the-ingestion-layer)
covers these steps in depth.
=#

X = TimeArray(CSV.File(joinpath(@__DIR__, "../examples/SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
rd = prices_to_returns(X)

#=
On a price table, `prices_to_returns(X)` is the same call as
`prices_to_returns(price_ingestion(PriceIngestion(), X))`. Write the two calls when you have more
than one table. [`price_ingestion`](@ref) takes factor prices as `F`, benchmark prices as `B`, and
implied volatilities as `iv`. By default it aligns them on the dates of the asset prices. The
[`PriceIngestion`](@ref) estimator also sets how to collapse the prices to a lower frequency. The
conversion then puts the factor returns in `rd.F` and the benchmark returns in `rd.B`, on the same
[`ReturnsResult`](@ref) as the asset returns.
[The point-in-time universe](@ref user-guide-the-point-in-time-universe) runs these two calls on a price table
with gaps.

## 2. Returns to a prior

[`prior`](@ref) applies a prior estimator to a [`ReturnsResult`](@ref) and returns the moments.
The JuMP, clustering and meta-optimisers use [`EmpiricalPrior`](@ref) by default. It computes the
sample mean and the sample covariance, and then repairs the covariance to the nearest positive
definite matrix if it needs to. We compute it and print the mean and the volatility of each asset.
=#

pr = prior(EmpiricalPrior(), rd)

pretty_table(DataFrame("Asset" => rd.nx, "Expected return" => pr.mu,
                       "Volatility" => sqrt.(diag(pr.sigma))); formatters = [resfmt],
             title = "Empirical prior: per-asset mean and volatility")

#=
## 3. Other priors

You call every prior estimator with `prior(pe, rd)`, and you change the prior by changing its
first argument. The common alternatives are these:

  - [`FactorPrior`](@ref) computes the moments from a factor model. See
    [Factor Priors](@ref example-factor-priors).
  - [`BlackLittermanPrior`](@ref) combines the moments of a market equilibrium with your views.
    See [Black-Litterman](@ref example-black-litterman). Three more priors
    of the same family are [`BayesianBlackLittermanPrior`](@ref),
    [`FactorBlackLittermanPrior`](@ref), which takes views on the factors, and
    [`AugmentedBlackLittermanPrior`](@ref), which takes views on the assets and on the factors
    together. See
    [Advanced Black-Litterman](@ref example-advanced-black-litterman-variants).
  - [`EntropyPoolingPrior`](@ref) changes the probability of each historical scenario until the
    scenarios satisfy your views, and it takes views on any moment. See
    [Entropy Pooling](@ref example-entropy-pooling).
  - [`OpinionPoolingPrior`](@ref) combines several entropy pooling priors, each with its own
    views, into one probability for each scenario, and computes the moments under those
    probabilities. See [Opinion Pooling](@ref example-opinion-pooling).
  - [`CrossSectionalFactorPrior`](@ref) computes the moments from a factor model that it fits
    across the assets on each date, not through time. On each date it regresses the returns of
    the assets on their exposures of the date before, by default. It therefore needs no factor
    returns, and the set of assets can change from date to date.

A cross-sectional prior needs more input than the others. It does not read `F`. It reads an
[`AssetPanel`](@ref) of data for each asset on each date, such as a market capitalisation, a book
equity or an industry label, which the returns hold in `rd.pnl`. You give it a list of pairs. Each
pair names a factor and the estimator that computes the exposures of the assets to that factor from
the panel. An industry label gives one factor for each industry, and one pair then gives many
factors. The page
[Cross-sectional factor model, end to end](@ref example-cross-sectional-factor-model-end-to-end)
fits one, and
[Cross-sectional factor model through a Pipeline](@ref example-cross-sectional-factor-model-through-a-pipeline)
gets the same weights through a [`Pipeline`](@ref).

Three settings of a [`CrossSectionalFactorPrior`](@ref) matter on a universe with gaps, and with a
robust estimator of the residual correlations in its `ce`, inside a
[`ThresholdedCovariance`](@ref).

  - `ufmask`: a factor return that no asset supports on a date is a gap to the factor prior under
    [`MaskedUnfittedReturn`](@ref), the default.
  - `min_core`: a robust `ce` reads only the assets with enough observations, a [`CountOf`](@ref) of
    rows or a [`FractionOf`](@ref) of them.
  - `scomp`: the correlations of the other assets. [`DiagonalCompletion`](@ref), the default, sets
    them to zero, and [`PairwiseCompletion`](@ref) fits each pair on the rows that it shares.

Rows that arrive over time need no fit from the start. [`partial_fit!`](@ref) adds them to the
fitted prior, with any `ve`. Of the two pages above, the first shows the three settings and the
second the update.

[`EmpiricalPrior`](@ref) holds a covariance estimator in its field `ce`, and you can change it for
another, such as a denoised covariance or the Gerber covariance. The page
[Covariance Estimation](@ref example-covariance-estimation) compares them. A
moment estimator can also use only the last part of the sample, or weight the recent returns more
than the old ones. Use this when the recent returns describe the market better than the full
sample does, as the page
[Windowed Estimators](@ref example-windowed-moment-estimators) shows.
[`RegimeAdjustedExpWeightedVariance`](@ref) and [`RegimeAdjustedExpWeightedCovariance`](@ref)
multiply an exponentially weighted estimate by a factor that measures how far the recent
standardised returns are from their usual size.

## 4. A prior that resists bad days

A few extreme rows can decide the sample mean and the sample covariance. Choose a robust estimator
when those rows are data errors, or an episode that you do not want to price. Keep the sample
moments when the extreme days are the risk that you want to measure. A robust covariance goes in
the `ce` slot, and [`RobustExpectedReturns`](@ref) in the `me` slot, which takes the location of a
robust fit.

| Estimator | Choose it when |
|:--------- |:-------------- |
| [`MinimumCovarianceDeterminant`](@ref) | Bad rows come in clusters, and you want a flag for each row. |
| [`MMCovariance`](@ref), [`SCovariance`](@ref) | You want soft weights, and less loss on clean data with `MMCovariance`. |
| [`TylerCovariance`](@ref) | The tails are heavy and the bad rows are scattered. |
| `shr` of [`TylerCovariance`](@ref) or [`MinimumCovarianceDeterminant`](@ref) | The window has no more observations than assets. |

`fit(ce, rd.X)` gives a [`RobustCovarianceResult`](@ref), which holds the squared distance `d2`,
the weight `w` and the flag `outliers` of each row. We fit a robust prior and count the rows that
the MCD flags.
=#

robust = prior(EmpiricalPrior(; ce = MinimumCovarianceDeterminant(),
                              me = RobustExpectedReturns()), rd)
mcd = fit(MinimumCovarianceDeterminant(), rd.X)

pretty_table(DataFrame("Rows" => size(rd.X, 1),
                       "Flagged by the MCD" => count(mcd.outliers));
             title = "Outlier flags of the one year sample")

@assert robust.sigma ≈ mcd.sigma
@assert robust.mu == mcd.mu

#=
The defaults answer most cases. These settings change them.

  - The MCD takes its search from [`DetMCD`](@ref) or [`FastMCD`](@ref), its second step from
    [`MinimumCovarianceDeterminantReweighting`](@ref) or [`BisquareReweighting`](@ref), and its small-sample factor from
    [`MinimumCovarianceDeterminantSmallSampleCorrection`](@ref).
  - The S estimate takes `rho` from [`BisquareRho`](@ref), or [`RockeRho`](@ref) for many assets,
    and its search from [`DetS`](@ref), [`FastS`](@ref) or [`RobustStartS`](@ref). The MM estimate
    tunes its second step to [`ShapeEfficiency`](@ref) or [`LocationEfficiency`](@ref).
  - Ties and short windows can defeat a fit. [`DropExactFit`](@ref), [`DropDegenerateStart`](@ref),
    [`FiniteSampleRightSide`](@ref) or [`AsymptoticRightSide`](@ref), and [`ClimbJointFit`](@ref),
    [`FixPilotCentre`](@ref) or [`BisectJointFit`](@ref) state what the fit does then.
  - Each setting can hold a [`TimeDependent`](@ref) schedule, which a cross-validation resolves at
    each fold.
  - A fit that cannot answer for the values of its data raises a [`SingularFitError`](@ref). A prior
    turns it into `NaN` moments with a warning, and [`optimise`](@ref) then runs the fallback `fb`
    of the optimiser.

A distance for clustering and an uncertainty set read a robust estimator as they read any other.
The page [Robust covariance estimation](@ref example-robust-covariance-estimation) runs each of
these on returns with bad days.

The variance slot `ve` of many estimators, such as [`KendallCovariance`](@ref), takes any
`StatsBase.CovarianceEstimator`, one of another package included. The docstring of the field
says so where it does.
[`covariance_forecast_evaluation`](@ref) scores such an estimator too, as the page
[Covariance Estimation](@ref example-covariance-estimation) shows.

## 5. A first look at the data

[`plot_prior`](@ref) shows a prior in one figure: the expected returns, the volatility of each
asset and the correlation matrix. Look at it before you optimise, to find an asset with an
expected return or a volatility that you do not expect.
=#

plot_prior(pr, rd)

#src ## Findings (authoring dogfooding — stripped from rendered docs)
#src - Shallow guide page split from the monolith §1 (Computing returns). Keeps the blessed
#src   minimal path (prices_to_returns → prior(EmpiricalPrior())) and defers depth to the
#src   2_moments_priors examples via cross-links. Verified end-to-end on kaimon.
#src - Uses the 1-year SP500 slice (single TimeArray) rather than the monolith's heterogeneous
#src   asset+factor+benchmark load, to keep the front-of-guide example minimal; the factor/
#src   benchmark capability is described in prose in §1.
