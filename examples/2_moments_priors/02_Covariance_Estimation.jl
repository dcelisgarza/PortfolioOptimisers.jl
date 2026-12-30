#=
```@meta
Description = "Covariance estimation in PortfolioOptimisers.jl: denoising and sparsification of the covariance of a short, noisy return sample."
```

# [Covariance estimation](@id example-covariance-estimation)

Almost every optimiser reads the covariance matrix, and a short window estimates it badly.
With ``N`` assets and a little more than ``N`` observations, the sample covariance is noisy
and ill-conditioned. Mean-variance optimisation inverts it in effect, and the inverse
amplifies the noise. Two families of fixes help.

  - Denoising separates the signal from the noise in the eigenvalues of the matrix.
    [`Denoise`](@ref) takes one of three algorithms for the eigenvalues below the noise
    threshold. [`FixedDenoise`](@ref) replaces them with their mean. [`ShrunkDenoise`](@ref)
    keeps the diagonal of their part of the matrix and shrinks its other entries toward zero.
    Its weight `alpha` also takes [`ConditionNumberAlpha`](@ref), which keeps the most of
    those entries at which the condition number of the matrix meets a bound.
    [`SpectralDenoise`](@ref) sets them to zero, which leaves a nearly singular matrix, as
    section 2 shows. [`NonlinearShrinkage`](@ref) has no threshold. It moves each eigenvalue by
    an amount of its own.
  - Sparsification imposes a structure on the inverse. [`LoGo`](@ref) keeps only the entries
    that a network of the assets supports, and it builds the network from a similarity
    measure such as [`MaximumDistanceSimilarity`](@ref) or [`ExponentialSimilarity`](@ref).
    [`GraphicalLassoCovariance`](@ref) needs no network. It puts a penalty on the entries of the
    inverse, and the penalty sets the small ones to zero.

You configure a denoiser and `LoGo` through [`MatrixProcessing`](@ref), the `mp` field of
[`PortfolioOptimisersCovariance`](@ref). The graphical lasso is a covariance estimator, so it goes
in the `ce` field of that type. A prior takes the whole estimator in its own `ce` field.

!!! tip "When to reach for this"
    Reach for denoising or sparsification when your window is short next to the number of
    assets and you run anything that reads the covariance, such as mean-variance
    optimisation, risk budgeting or clustering. A lower condition number gives a more stable
    inverse, and weights that move less when the data changes a little. Compare condition
    numbers before you settle on a technique.
=#

using PortfolioOptimisers, PrettyTables, LinearAlgebra

mmtfmt = (v, i, j) -> begin
    if j == 1
        return v
    else
        return isa(v, Number) ? "$(round(v, digits=6))" : v
    end
end;
resfmt = (v, i, j) -> begin
    if j == 1
        return v
    else
        return isa(v, Number) ? "$(round(v*100, digits=3)) %" : v
    end
end;

#=
## 1. The data

We load the daily prices of 20 assets over the last 253 trading days, and convert them to
returns.
=#

using CSV, TimeSeries, DataFrames

X = TimeArray(CSV.File(joinpath(@__DIR__, "..", "SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
rd = prices_to_returns(X)

#=
## 2. Covariance estimators

We build one prior per covariance estimator and change only the `ce` field. The expected
returns stay at the sample mean. We compare the sample covariance with four denoisers, two LoGo
sparsifications and the graphical lasso.
=#

ces = ["Vanilla" => PortfolioOptimisersCovariance(),
       "FixedDenoise" => PortfolioOptimisersCovariance(;
                                                       mp = MatrixProcessing(;
                                                                             dn = Denoise(;
                                                                                          noise = FixedDenoise()))),
       "ShrunkDenoise" => PortfolioOptimisersCovariance(;
                                                        mp = MatrixProcessing(;
                                                                              dn = Denoise(;
                                                                                           noise = ShrunkDenoise(;
                                                                                                                 alpha = 0.5)))),
       "SpectralDenoise" => PortfolioOptimisersCovariance(;
                                                          mp = MatrixProcessing(;
                                                                                dn = Denoise(;
                                                                                             noise = SpectralDenoise()))),
       "LoGo(MaxDist)" =>
           PortfolioOptimisersCovariance(; mp = MatrixProcessing(; custom = LoGo())),
       "LoGo(ExpDist)" => PortfolioOptimisersCovariance(;
                                                        mp = MatrixProcessing(;
                                                                              custom = LoGo(;
                                                                                            sim = ExponentialSimilarity()))),
       "Nonlinear" => PortfolioOptimisersCovariance(;
                                                    mp = MatrixProcessing(; dn = NonlinearShrinkage())),
       "GraphicalLasso" => PortfolioOptimisersCovariance(; ce = GraphicalLassoCovariance())]

prs = [k => prior(EmpiricalPrior(; ce = ce), rd) for (k, ce) in ces]

#=
A lower condition number means a better-posed problem. On this data `FixedDenoise` lowers it
the most, and `SpectralDenoise` raises it by many orders of magnitude. Measure it on your own
data before you trust a technique.
=#

pretty_table(DataFrame(; :estimator => [k for (k, _) in prs],
                       Symbol("cond(sigma)") => [cond(p.sigma) for (_, p) in prs]);
             formatters = [mmtfmt], title = "Covariance conditioning by estimator")

#=
### The two nonlinear shrinkage formulas

The default form of `NonlinearShrinkage` reads the weight of each observation, so it also fits an
exponentially weighted covariance. `NonlinearShrinkage(; form = QuadraticInverseShrinkage())` reads
one number, the effective number of observations. [`QuadraticInverseShrinkage`](@ref) is the better
form when that number is less than about a fifth of the number of assets, as with a very fast decay.

### The zeros of the graphical lasso

A zero in the inverse covariance says that two assets have no correlation left once you know the
returns of all the others. [`graphical_lasso`](@ref) returns that inverse in `theta`, beside the
covariance and the strength of the penalty in `gamma`. The default strength is a fixed fraction of
the largest one that matters. A [`CrossValidatedStrength`](@ref) picks the strength by the fit on
held-out folds instead. We count the pairs that each strength sets to zero.
=#

gls = ["Default strength" => GraphicalLassoCovariance(),
       "Cross-validated strength" =>
           GraphicalLassoCovariance(; strength = CrossValidatedStrength())]
fits = [graphical_lasso(gl, rd.X) for (_, gl) in gls]
pairs_off = [(i, j) for j in axes(rd.X, 2) for i in 1:(j - 1)]

pretty_table(DataFrame("Strength" => first.(gls), "gamma" => [f.gamma for f in fits],
                       "Pairs" => length(pairs_off),
                       "Zeros in the inverse" =>
                           [count(((i, j),) -> iszero(f.theta[i, j]), pairs_off)
                            for f in fits]);
             formatters = [(v, i, j) -> v isa AbstractFloat ? round(v; sigdigits = 4) : v],
             title = "Pairs of assets that the penalty sets to zero")

#=
The stronger penalty gives more zeros and a simpler model of the dependence. On this data the folds
pick the weaker one.

## 3. Visualising the eigenspectrum

[`plot_eigenspectrum`](@ref) draws the eigenvalues of a covariance matrix as bars, with the
Marchenko-Pastur upper bound ``\lambda_+`` of that covariance, and the lower bound ``\lambda_-``
when there are fewer assets than observations, as here. A bar above the upper line is larger
than noise alone would give. `Denoise` does not use this line. It fits its own threshold to the
eigenvalues of the correlation matrix.
=#

using StatsPlots
# The eigenvalues of the sample covariance.
plot_eigenspectrum(prs[1].second, rd)
# The eigenvalues after `FixedDenoise`.
plot_eigenspectrum(prs[2].second, rd)
# The eigenvalues after `ShrunkDenoise`.
plot_eigenspectrum(prs[3].second, rd)
# The eigenvalues after `SpectralDenoise`.
plot_eigenspectrum(prs[4].second, rd)
# The eigenvalues after LoGo sparsification with the maximum distance similarity.
plot_eigenspectrum(prs[5].second, rd)
# The eigenvalues after `NonlinearShrinkage`.
plot_eigenspectrum(prs[7].second, rd)

#=
## 4. Minimum-variance portfolios

The minimum-variance portfolio reads only the covariance, so it isolates the estimator. We solve
it with each prior and compare the weights.
=#

using Clarabel

slv = Solver(; name = :clarabel1, solver = Clarabel.Optimizer,
             settings = Dict("verbose" => false),
             check_sol = (; allow_local = true, allow_almost = true))

ress = [k => optimise(MeanRisk(; r = Variance(), obj = MinimumRisk(),
                               opt = JuMPOptimiser(; pe = p, slv = slv))) for (k, p) in prs]

pretty_table(DataFrame(["Assets" => rd.nx; [k => r.w for (k, r) in ress]]);
             formatters = [resfmt],
             title = "Minimum-variance weights by covariance estimator")

#=
We stack the same weights into one bar per covariance estimator.
=#

plot_stacked_bar_composition([r for (_, r) in ress], rd;
                             xticks = (1:length(ress), [k for (k, _) in ress]))

#=
## 5. An estimator from another package

Many estimators read the volatilities of the assets from a variance estimator in their field `ve`.
When the docstring of that field says so, it takes any `StatsBase.CovarianceEstimator`, so an
estimator of another package works without a wrapper. [`KendallCovariance`](@ref) takes its
correlations from Kendall's rank correlation and its volatilities from the estimator in `ve`. We
give it the `SimpleCovariance` of `StatsBase`, with and without the correction of the divisor,
next to the default of the library.
=#

using StatsBase, Statistics

function kendall(corrected)
    return KendallCovariance(; ve = StatsBase.SimpleCovariance(; corrected = corrected))
end
default_cov = cov(KendallCovariance(), rd.X)
foreign = [cov(kendall(corrected), rd.X) for corrected in (true, false)]
ratios = [extrema(S ./ default_cov) for S in foreign]

pretty_table(DataFrame("ve" => ["SimpleCovariance(; corrected = true)",
                                "SimpleCovariance(; corrected = false)"],
                       "Smallest ratio" => first.(ratios),
                       "Largest ratio" => last.(ratios)); formatters = [mmtfmt],
             title = "Each entry divided by the entry with the default ve")

@assert isapprox(foreign[1], default_cov)
@assert isapprox(foreign[2], default_cov * (size(rd.X, 1) - 1) / size(rd.X, 1))

#=
The corrected estimator gives the matrix of the default. The other divides by the number of
observations ``T`` in place of ``T - 1``, and every entry shrinks by the same factor.

[`covariance_forecast_evaluation`](@ref) scores a covariance forecast against what happened next,
and it takes an estimator of another package in the same way. We score `SimpleCovariance` and the
library's [`Covariance`](@ref) over the same walk-forward.
=#

walk = IndexWalkForward(126, 21)
scores = [covariance_forecast_evaluation(ce, rd, walk)
          for ce in (StatsBase.SimpleCovariance(; corrected = true), Covariance())]

pretty_table(DataFrame("Fold" => eachindex(scores[1].frobenius),
                       "Frobenius error, SimpleCovariance" => scores[1].frobenius,
                       "Frobenius error, Covariance" => scores[2].frobenius);
             formatters = [(v, i, j) -> j == 1 ? v : round(v; sigdigits = 4)],
             title = "Forecast error of the covariance in each fold")

@assert isapprox(scores[1].frobenius, scores[2].frobenius)

#=
The evaluation also scores the variance that the forecast gives a test portfolio. The default
portfolio is the inverse-volatility one of each fold. `w` takes a portfolio of your own, or a vector
of them, and a long-short portfolio works too. The evaluation divides the weights by the sum of their
absolute values, so only their proportions count. We score a pair trade that is long one asset and
short another, and the same trade at ten times the size.
=#

pair = [1.0; -1.0; zeros(size(rd.X, 2) - 2)]
pair_scores = covariance_forecast_evaluation(Covariance(), rd, walk; w = [pair, 10 * pair])

pretty_table(DataFrame("Fold" => axes(pair_scores.portfolio_qlike, 1),
                       "Pair trade" => pair_scores.portfolio_qlike[:, 1],
                       "Ten times the pair trade" => pair_scores.portfolio_qlike[:, 2]);
             formatters = [(v, i, j) -> j == 1 ? v : round(v; sigdigits = 4)],
             title = "QLIKE loss of the variance of a long-short portfolio in each fold")

#=
The two columns are equal. A lower loss is better, and only the difference between two forecasts of
the same portfolio carries information.
=#

#src ## Findings (authoring dogfooding — stripped from rendered docs)
#src - Rewritten as a focused covariance page (ADR 0014 ex08 split): expected-returns shrinkage
#src   moved to 01_Expected_Returns_Estimation, higher moments to 03_Higher_Moment_Estimation.
#src   Only the `ce` field varies; me held at the sample mean so the comparison isolates
#src   covariance.
#src - Confirmed the SpectralDenoise caveat empirically: cond(sigma) Vanilla ≈ 177, FixedDenoise
#src   ≈ 87, but SpectralDenoise ≈ 4.6e13 (worse). Kept as a teaching point. All minimum-variance
#src   optimisations solve. Rolled up to #126.
