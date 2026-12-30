#=
```@meta
Description = "BrownianDistanceVariance and VarianceSkewKurtosis in PortfolioOptimisers.jl: a dispersion measure built from distances, and a measure of the higher moments."
```

# [`BrownianDistanceVariance` and `VarianceSkewKurtosis`](@id example-browniandistancevariance-and-varianceskewkurtosis)

Some risk measures respond to parts of the return distribution that the variance and the
conditional value at risk do not measure. This page shows two of them.

  - [`BrownianDistanceVariance`](@ref) measures the dispersion of the portfolio returns with
    an upper bound on their distance variance, the Brownian distance covariance of the return
    series with itself. It is built from the absolute differences between the returns of
    every pair of days, not from their deviations about the mean.
  - [`VarianceSkewKurtosis`](@ref) combines the variance, the skewness and the kurtosis in one
    objective. Its model is a semidefinite relaxation with one large positive semidefinite
    matrix, so a first-order solver such as SCS suits it.

!!! tip "When to reach for this"
    Reach for `BrownianDistanceVariance` when you want a measure of dispersion built from the
    differences between pairs of returns, not from their deviations about the mean. Reach for
    `VarianceSkewKurtosis` when the
    third and fourth moments of the portfolio return matter, for example when the assets
    have fat tails or skewed payoffs that mean-variance optimisation ignores.

!!! warning "Solvers and the size of the sample"
    - `BrownianDistanceVariance` holds the mean distance between pairs of returns inside the
    model. The default sorting network grows as `T log² T` in the number of observations, and
    the pair formulations grow as `T²`. The solve time grows faster than the model. This
    example uses 50 observations to keep the model small.
    - `VarianceSkewKurtosis` builds a large semidefinite problem. This example solves it
    with SCS, and you can use another solver that handles large semidefinite problems.
    It also needs a [`HighOrderPriorEstimator`](@ref), which computes the coskewness and the
    cokurtosis that the risk measure uses. This example uses the same 50 observations.
=#

using PortfolioOptimisers, PrettyTables, DataFrames, Statistics, JuMP

resfmt = (v, i, j) -> begin
    if j == 1
        return v
    else
        return isa(v, Number) ? "$(round(v * 100, digits = 3)) %" : v
    end
end;

using CSV, TimeSeries, Clarabel, SCS

#=
## 1. The data: 50 observations

Both measures use the last 50 daily returns. The number of returns `T` sets the size of the
model of `BrownianDistanceVariance`.
=#

X = TimeArray(CSV.File(joinpath(@__DIR__, "..", "SP500.csv.gz")); timestamp = :Date)[(end - 50):end]
rd = prices_to_returns(X)
pr = prior(EmpiricalPrior(), rd)

slv = [Solver(; name = :clarabel1, solver = Clarabel.Optimizer,
              settings = Dict("verbose" => false),
              check_sol = (; allow_local = true, allow_almost = true)),
       Solver(; name = :clarabel2, solver = Clarabel.Optimizer,
              settings = Dict("verbose" => false, "max_step_fraction" => 0.95),
              check_sol = (; allow_local = true, allow_almost = true)),
       Solver(; name = :clarabel3, solver = Clarabel.Optimizer,
              settings = Dict("verbose" => false, "max_step_fraction" => 0.9),
              check_sol = (; allow_local = true, allow_almost = true)),
       Solver(; name = :clarabel4, solver = Clarabel.Optimizer,
              settings = Dict("verbose" => false, "max_step_fraction" => 0.85),
              check_sol = (; allow_local = true, allow_almost = true))]

opt = JuMPOptimiser(; pe = pr, slv = slv)

#=
## 2. Brownian distance variance

### 2.1 `mean_distance`: the mean distance

The measure is twice the variance of the portfolio returns plus the square of their mean
pairwise distance. The variance needs no extra rows, and `mean_distance` selects the rows of the mean
distance. The mean distance is an ordered weighted average of the returns, so by default
[`BrownianDistanceVariance`](@ref) writes it with a sorting network,
`SortingNetworkOrderedWeightsArray`. Section 2.3 shows the other choices.
=#

res_bdvar = optimise(MeanRisk(; r = BrownianDistanceVariance(), opt = opt))

#=
`InequalityBrownianDistanceVariance` writes one distance variable for each pair of returns, and
bounds it from below with two linear inequalities. The model grows with the square of the
number of observations, and on a short sample with few assets it can be the faster choice.
=#

res_bdvar_ineq = optimise(MeanRisk(;
                                   r = BrownianDistanceVariance(;
                                                                mean_distance = InequalityBrownianDistanceVariance()),
                                   opt = opt))

#=
### 2.2 `formulation`: the sum of squares

A second choice, `formulation`, sets how the model writes the two squares. The default,
`QuadraticRiskExpression`, writes them as a quadratic expression. `RSOCRiskExpression` writes each one with a
rotated second-order cone. The docstring of [`BrownianDistanceVariance`](@ref) gives the
measured advice for each choice. We print the weights of the three formulations side by side.
=#

res_bdvar_rsoc = optimise(MeanRisk(;
                                   r = BrownianDistanceVariance(;
                                                                formulation = RSOCRiskExpression()),
                                   opt = opt))

pretty_table(DataFrame(; :assets => rd.nx, :BDVar_default => res_bdvar.w,
                       :BDVar_ineq => res_bdvar_ineq.w, :BDVar_rsoc => res_bdvar_rsoc.w);
             formatters = [resfmt])

#=
The three columns show the same portfolio. The formulations differ in how they build the model,
not in what the model optimises.

### 2.3 The closed form, and the ordered-weights formulations

The value of the measure has a closed form, ``2 \sigma^2 + \bar{D}^2``. Here ``\sigma^2`` is the
variance of the portfolio returns with divisor `T`, and ``\bar{D}`` is the mean of the absolute
differences between the returns of all pairs of days, a day with itself included. We compute it by
hand and compare it with [`expected_risk`](@ref).
=#

x = rd.X * res_bdvar.w
closed_form = 2 * var(x; corrected = false) + mean(abs(a - b) for a in x, b in x)^2
@assert isapprox(closed_form, expected_risk(BrownianDistanceVariance(), res_bdvar.w, rd.X);
                 rtol = 1e-10)

#=
The mean distance is an ordered weighted average of the returns, so `mean_distance` also takes the two
exact formulations of an [`OrderedWeightsArray`](@ref).
[`SortingNetworkOrderedWeightsArray`](@ref) is the default, and
[`ExactOrderedWeightsArray`](@ref) writes the assignment form, whose rows grow with `T²`. With
[`NormOneConeBrownianDistanceVariance`](@ref) and [`InequalityBrownianDistanceVariance`](@ref), the
two pair formulations, there are four choices. All four state the same problem, so they reach the
same risk. Under observation weights that differ, such as those of an [`EntropyPoolingPrior`](@ref),
the sorting network raises an error, and the other three stay exact. The risk changes little near
its minimum, so the weights differ more than the risks. The table prints the largest difference
between the weights of each formulation and those of the sorting network, and the size of each
model: its variables, and its rows, where a cone of dimension `n` counts as `n` rows.
=#

function model_rows(model)
    return sum(MOI.dimension(JuMP.constraint_object(c).set)
               for c in
                   JuMP.all_constraints(model; include_variable_in_set_constraints = false))
end

formulations = ["sorting network" => SortingNetworkOrderedWeightsArray(),
                "exact OWA" => ExactOrderedWeightsArray(),
                "pair inequalities" => InequalityBrownianDistanceVariance(),
                "pair cones" => NormOneConeBrownianDistanceVariance()]
res_alg2 = [optimise(MeanRisk(; r = BrownianDistanceVariance(; mean_distance = a),
                              opt = opt)) for (_, a) in formulations]
risks = [expected_risk(BrownianDistanceVariance(), r.w, rd.X) for r in res_alg2]
@assert all(isapprox(risks[1]; rtol = 1e-4), risks)

pretty_table(DataFrame(; :mean_distance => first.(formulations), :risk => risks,
                       :weight_gap =>
                           [maximum(abs.(r.w - res_alg2[1].w)) for r in res_alg2],
                       :variables => [JuMP.num_variables(r.model) for r in res_alg2],
                       :rows => [model_rows(r.model) for r in res_alg2]))

#=
### 2.4 Against the variance

We also minimise the variance, and plot the two portfolios. The Brownian distance variance
depends on the distances between the returns of pairs of days, and the variance on the squared
deviations about the mean, so the two portfolios can differ.
=#

res_var = optimise(MeanRisk(; r = Variance(), opt = opt))

using StatsPlots
plot_stacked_bar_composition([res_var, res_bdvar], rd)

#=
## 3. VarianceSkewKurtosis

### 3.1 High-order prior and SCS solver

We solve `VarianceSkewKurtosis` with SCS, and compute its prior with
`HighOrderPriorEstimator` on the same 50 observations as section 1.
=#

pr_ho = prior(HighOrderPriorEstimator(), rd)

scs_slv = Solver(; name = :scs, solver = SCS.Optimizer, settings = "verbose" => false,
                 check_sol = (; allow_local = true, allow_almost = true))
opt_ho = JuMPOptimiser(; pe = pr_ho, slv = scs_slv)

#=
### 3.2 Default composite

[`VarianceSkewKurtosis`](@ref) combines three measures.

  - [`Variance`](@ref) penalises dispersion.
  - [`Skewness`](@ref) enters with a negative sign, so a larger skewness lowers the risk, and
    returns skewed to the left raise it.
  - [`Kurtosis`](@ref) penalises fat tails.

Each measure has a scale of 1 by default. A larger scale gives that moment more weight in the
objective. We optimise with the default scales and print the return code.
=#

res_vsk = optimise(MeanRisk(; r = VarianceSkewKurtosis(), opt = opt_ho), rd)
println("VarianceSkewKurtosis retcode: $(res_vsk.retcode)")

#=
### 3.3 Custom component scales

To set how much each higher moment counts next to the variance, pass your own `Skewness` and
`Kurtosis` with a scale in their settings. The skewness takes `MaximisationRiskMeasureSettings`, and the
kurtosis takes [`RiskMeasureSettings`](@ref). We give both a scale of 2.
=#

r_vsk_heavy = VarianceSkewKurtosis(;
                                   sk = Skewness(;
                                                 settings = MaximisationRiskMeasureSettings(;
                                                                                            scale = 2.0)),
                                   kt = Kurtosis(;
                                                 settings = RiskMeasureSettings(;
                                                                                scale = 2.0)))
res_vsk_heavy = optimise(MeanRisk(; r = r_vsk_heavy, opt = opt_ho), rd)

#=
We print the two portfolios side by side. The larger scales double the skewness and kurtosis
terms of the objective. On these 50 daily returns, the weights move by up to about three
percentage points. `JNJ` grows, and `PEP` and `MRK` shrink.
=#

pretty_table(DataFrame(; :assets => rd.nx, :VarianceSkewKurtosis => res_vsk.w,
                       :VSK_heavy_tail => res_vsk_heavy.w); formatters = [resfmt])

#=
### 3.4 Comparison with plain variance (SCS)

We also minimise the variance with SCS on the same prior, so that only the risk measure differs,
and plot the three portfolios.
=#

res_var_scs = optimise(MeanRisk(; r = Variance(), opt = opt_ho))

plot_stacked_bar_composition([res_var_scs, res_vsk, res_vsk_heavy], rd)

#=
## Summary

  - We minimised [`BrownianDistanceVariance`](@ref) with Clarabel on 50 returns. Its value is
    ``2 \sigma^2 + \bar{D}^2``, and `mean_distance` picks how the model writes the mean distance
    ``\bar{D}``. Keep `T` moderate, because the solve time grows faster than the model.
  - We minimised [`VarianceSkewKurtosis`](@ref) with SCS, because the model is a
    large semidefinite problem. Pair it with [`HighOrderPriorEstimator`](@ref), whose
    coskewness and cokurtosis grow with the number of assets.
=#

#src ## Findings (authoring dogfooding — stripped from rendered docs)
#src - Page runs end-to-end (docs env) on the 50-obs slice. The `BrownianDistanceVariance`
#src   formulations (sorting network default, exact OWA, the two pair forms, `RSOCRiskExpression`)
#src   reach the same risk, confirming the section-2 prose. Both
#src   `VarianceSkewKurtosis` solves (default scales and heavy skew/kurtosis) return
#src   `OptimisationSuccess` with SCS.
#src - The 50-obs slice and the SCS requirement are load-bearing, not stylistic: VSK needs large PSD
#src   cones (Clarabel cannot solve them directly), and the solve time of BDVar grows fast with T. Both
#src   are flagged in the opening `!!! warning` so a reader who swaps in Clarabel or a 252-obs
#src   slice knows why it breaks. No solver warnings or plotting deprecations observed.
#src - COSMETIC: the `RSOCRiskExpression` column prints `-0.0 %` for zero weights (signed-zero from the
#src   rotated-cone formulation). Harmless in the table; not worth a fix.
