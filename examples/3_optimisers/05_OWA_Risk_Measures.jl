#=
```@meta
Description = "Ordered weighted average (OWA) risk measures in PortfolioOptimisers.jl: weight sorted returns to build tail and dispersion measures."
```

# [OWA risk measures](@id example-owa-risk-measures)

An ordered weighted average (OWA) risk measure is a weighted sum of the portfolio returns sorted
from worst to best. The weights of that sum, the OWA weights, decide which part of the
distribution counts most. Weights on the few worst returns give a tail measure like CVaR, and
weights spread over the whole distribution give a measure of dispersion.

This page covers three points about OWA measures.

  1. CVaR, the Gini mean difference, the tail Gini, the worst realisation and the range each
     have a closed-form weight vector. You can also pass your own `owa` to
     [`OrderedWeightsArray`](@ref).
  2. One family of OWA weights gives the *L-moments* of the return distribution. They describe
     the spread and the tails of the distribution without a model of its shape.
  3. The exact formulation of an OWA measure is a linear programme in the portfolio weights,
     and no OWA measure needs a covariance matrix. `MeanRisk`, `RiskBudgeting` and the other
     optimisers that take a risk measure accept an OWA measure.

!!! tip "When to reach for this"
    Reach for an OWA risk measure when you want a tail or dispersion measure that needs no
    covariance matrix and covers more cases than CVaR. It suits returns that are far from
    normal, where the variance or one quantile misses part of the distribution and you want
    the measure to depend on its whole shape.

!!! note "Exact and approximate formulations"
    [`OrderedWeightsArray`](@ref) has three formulations. `ExactOrderedWeightsArray` is a
    linear programme that adds `T × T` constraints for `T` observations, so it grows fast
    with the length of the sample. `SortingNetworkOrderedWeightsArray` gives the same exact risk
    through a relaxed sorting network of `O(T log² T)` linear constraints, so it is the exact
    formulation for a long sample. Its time of solve comes from the factorisation of the KKT
    matrix in each iteration. Clarabel factorises with QDLDL by default, one column at a time,
    and a supernodal factorisation is much faster. With eight assets, Clarabel with
    `direct_solve_method = :mkl` after `using Pardiso` solved `T = 1000` in 28 s, against
    299 s with QDLDL. MKL Pardiso runs on x86-64 only. Tulip with
    `KKT_System = Tulip.KKT.K1()` and `KKT_Backend = Tulip.KKT.TlpCholmod.Backend()` needs no
    other binary, and it solved the same problem in 40 s. The approximate one,
    `ApproximateOrderedWeightsArray`, is the default and the fastest. It replaces those constraints with one p-norm constraint for
    each entry of `p`, and it gives an upper bound on the exact risk that is close when the
    weights change almost linearly with rank. Every optimisation on this page uses the
    approximate formulation. The sorting network takes no observation weights that differ, and
    section 8 shows the weights.
=#

using PortfolioOptimisers, PrettyTables, DataFrames

resfmt = (v, i, j) -> begin
    if j == 1
        return v
    else
        return isa(v, Number) ? "$(round(v * 100, digits = 3)) %" : v
    end
end;

#=
## 1. Data and shared setup
=#

using CSV, TimeSeries, Clarabel

X = TimeArray(CSV.File(joinpath(@__DIR__, "..", "SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
rd = prices_to_returns(X)
T = size(rd.X, 1)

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
              settings = Dict("verbose" => false, "max_step_fraction" => 0.6,
                              "max_iter" => 1500, "tol_gap_abs" => 1e-4,
                              "tol_gap_rel" => 1e-4, "tol_ktratio" => 1e-3,
                              "tol_feas" => 1e-4, "tol_infeas_abs" => 1e-4,
                              "tol_infeas_rel" => 1e-4, "reduced_tol_gap_abs" => 1e-4,
                              "reduced_tol_gap_rel" => 1e-4, "reduced_tol_ktratio" => 1e-3,
                              "reduced_tol_feas" => 1e-4, "reduced_tol_infeas_abs" => 1e-4,
                              "reduced_tol_infeas_rel" => 1e-4),
              check_sol = (; allow_local = true, allow_almost = true))]

pr = prior(EmpiricalPrior(), rd)
opt = JuMPOptimiser(; pe = pr, slv = slv)

#=
## 2. Closed-form OWA weight vectors

The library has one function for the OWA weights of each classical case. Each function takes
`T`, the number of observations, and returns a vector of length `T`. We pass each vector as `owa`
to [`OrderedWeightsArray`](@ref) to build a risk measure.

| Function | Measure | What it measures |
| -------- | ------- | ---------------- |
| `owa_gmd(T)` | Gini mean difference | The mean absolute difference over all pairs of returns, a dispersion measure |
| `owa_cvar(T)` | CVaR | The CVaR at 5 %, written as an OWA measure |
| `owa_tg(T)` | Tail Gini | The Gini spread within the worst tail, which depends on the shape of the tail as well as its level |
| `owa_tg_rg(T)` | Tail Gini range | The tail Gini of the worst returns and of the best returns together, a measure of both tails |
| `owa_wr(T)` | Worst realisation | The negative of the worst return, so only the worst day counts |
| `owa_rg(T)` | Range | The best return minus the worst return |
| `owa_cvar_rg(T)` | CVaR range | The mean of the best 5 % of returns minus the mean of the worst 5 % |
| `owa_l_moment_crm(T)` | L-moment CRM | A convex risk measure built from the L-moments of order 2 to `k`, with `k = 2` by default |
=#

r_gmd = OrderedWeightsArray(; owa = owa_gmd(T))
r_cvar = OrderedWeightsArray(; owa = owa_cvar(T))
r_tg = OrderedWeightsArray(; owa = owa_tg(T))
r_tgrg = OrderedWeightsArray(; owa = owa_tg_rg(T))
r_wr = OrderedWeightsArray(; owa = owa_wr(T))
r_rg = OrderedWeightsArray(; owa = owa_rg(T))
r_cvarrg = OrderedWeightsArray(; owa = owa_cvar_rg(T))
r_lcrm = OrderedWeightsArray(; owa = owa_l_moment_crm(T; k = 5))

#=
## 3. Minimising each OWA risk measure

We build a minimum-risk `MeanRisk` portfolio for each OWA measure and print the weights. Every
measure uses the default `ApproximateOrderedWeightsArray`, so Clarabel solves each one as a conic
problem.
=#

rs = [r_gmd, r_cvar, r_tg, r_tgrg, r_wr, r_rg, r_cvarrg, r_lcrm]
names_r = ["GMD", "CVaR", "TailGini", "TailGiniRange", "WorstReal", "Range", "CVaRRange",
           "L-moment"]

results = [optimise(MeanRisk(; r = r, opt = opt)) for r in rs]

pretty_table(DataFrame(hcat(rd.nx, [r.w for r in results]...),
                       [:assets; Symbol.(names_r)...]); formatters = [resfmt])

#=
Every portfolio minimises a risk, but each measure counts a different part of the distribution,
so the portfolios differ.

  - `GMD` weights every pair of days, so every day counts.
  - `CVaR` uses only the worst 5 % of days and ignores smaller losses.
  - `TailGini` also uses the worst days, and it responds to the Gini spread within the tail
    as well as to its level.
  - `WorstReal` depends on one day and `Range` on two days, so the solver chooses the weights that
    improve those days alone.
  - `L-moment` uses the L-moments of order 2 to 5, `k = 5`. The second L-moment alone has half
    the GMD weights, and the higher orders add weight on the tails. On this sample the
    portfolio holds the same assets as `GMD`, with different weights. Section 7 changes
    the mix of the orders.
=#

using StatsPlots
plot_stacked_bar_composition(results, rd)

#=
## 4. Default approximate formulation

[`OrderedWeightsArray`](@ref) with no arguments uses the Gini mean difference weights,
`owa_gmd`, and the formulation `ApproximateOrderedWeightsArray` with `p = [2, 3, 4, 10, 50]`. This is
the GMD measure of section 3. We print the largest absolute difference between its weights and
the weights of the `GMD` column. A difference of zero means that the two portfolios are the
same.

Use the approximate formulation when the time of the solve matters most. When the weights are far
from linear in rank, the approximation is less close, so use an exact formulation:
`SortingNetworkOrderedWeightsArray` for a long sample, and `ExactOrderedWeightsArray` for a short one.
For a long sample, give the solver a supernodal factorisation, as the note at the top of this
page states.
=#

r_approx = OrderedWeightsArray()
res_approx = optimise(MeanRisk(; r = r_approx, opt = opt))
println("Largest weight difference from the GMD column: ",
        maximum(abs, res_approx.w .- results[1].w))

#=
## 5. OWA range measures for both tails

[`OrderedWeightsArrayRange`](@ref) builds a *range* measure from two OWA weight vectors, `owa_lo`
for the worst returns and `owa_hi` for the best returns. The measure weights the sorted returns by
`owa_lo - owa_hi`, which covers the worst returns through `owa_lo` and the best through `owa_hi`. This is the
OWA form of a risk measure for both tails.

`owa_hi` is held reversed. If you give no `owa_hi`, the constructor reverses `owa_lo` and uses it for the
best returns. If you give `owa_hi`, you must give it reversed, with `reverse(v)` for a vector or
`reverse ∘ f` for a function. An unreversed `owa_hi` cancels the worst returns of `owa_lo` instead of
adding the best returns.

The default range takes `owa_tg` for both tails, which gives the same weights as `owa_tg_rg`.
Its portfolio still differs from the `TailGiniRange` column of section 3. The approximate
formulation of a range approximates each tail on its own and adds the two, and the
`TailGiniRange` measure of section 3 approximates the combined weights in one block. The two
tails give the tighter relaxation, so [`OWA_RG`](@ref), [`OWA_CVaR_RG`](@ref) and
[`OWA_TG_RG`](@ref) build an `OrderedWeightsArrayRange`. We also build a range from `owa_cvar`
and `owa_wr`, the CVaR of the losses plus the largest return.
=#

r_range_default = OrderedWeightsArrayRange()

T_obs = T
r_range_custom = OrderedWeightsArrayRange(; owa_lo = owa_cvar(T_obs),
                                          owa_hi = reverse(owa_wr(T_obs)))

res_range_d = optimise(MeanRisk(; r = r_range_default, opt = opt))
res_range_c = optimise(MeanRisk(; r = r_range_custom, opt = opt))

pretty_table(DataFrame(; :assets => rd.nx, :TailGiniRange => res_range_d.w,
                       :CVaR_plus_MaxReturn => res_range_c.w); formatters = [resfmt])

#=
## 6. Maximum risk-adjusted ratio with an OWA measure

An OWA measure can also be the risk in the ratio objective. We maximise the return, net of the
risk-free rate, per unit of Gini mean difference.
=#

rf = 4.2 / 100 / 252
res_ratio = optimise(MeanRisk(; r = r_gmd, obj = MaximumRatio(; rf = rf), opt = opt))
println("GMD ratio portfolio, max weight: $(round(maximum(res_ratio.w)*100; digits=2)) %")
pretty_table(DataFrame(; :assets => rd.nx, :weight => res_ratio.w); formatters = [resfmt])

#=
## 7. The risk aversion `g` of the L-moment CRM

[`NormalisedConstantRelativeRiskAversion`](@ref) builds the weights of the L-moment CRM from a
risk aversion `g`, with `0 < g < 1`. We use the L-moments of order 2 to 5, `k = 5`. A larger
`g` gives the higher-order L-moments more weight, and the OWA weights then put more of their
mass on the worst returns. A smaller `g` brings the measure closer to the second L-moment,
which is half the Gini mean difference.

We minimise the measure for `g` equal to 0.25, 0.5 and 0.75. The default is `g = 0.5`, which
is the `L-moment` measure of section 3, so the `g=0.5` column repeats that column.
=#

gs = [0.25, 0.5, 0.75]
lcrm_results = map(gs) do g
    w_lcrm = owa_l_moment_crm(T, NormalisedConstantRelativeRiskAversion(; g = g); k = 5)
    r_lcrm_g = OrderedWeightsArray(; owa = w_lcrm)
    return optimise(MeanRisk(; r = r_lcrm_g, opt = opt))
end

pretty_table(DataFrame(hcat(rd.nx, [r.w for r in lcrm_results]...),
                       [:assets, Symbol.("g=" .* string.(gs))...]); formatters = [resfmt])

#=
As `g` rises, the portfolio moves weight from PEP to JNJ, and every other weight changes by
less than one percentage point. The bars run from the smallest `g` on the left to the largest
on the right.
=#

plot_stacked_bar_composition(lcrm_results, rd)

#=
## 8. Observation weights

So far every day counts the same. An OWA measure also takes observation weights in its field `w`, for
example to make recent days count more. They are not the OWA weights in `owa`: an observation weight
belongs to a day, and an OWA weight belongs to a rank. A prior whose result holds observation
weights in its field `w`, such as an [`EntropyPoolingPrior`](@ref), hands them to the measure. An
[`EmpiricalPrior`](@ref) does not, even when its moments are weighted, so state `w` on the measure.

We let the weight of a day halve every 60 days. The CVaR written as an OWA measure and
[`ConditionalValueatRisk`](@ref) then give the same number again, on the equal-weight portfolio.
=#

using StatsBase

w_day = eweights(1:T, 1 - exp2(-1 / 60); scale = true)
w_eq = fill(1 / length(rd.nx), length(rd.nx))
cvar_values = [expected_risk(r, w_eq, rd.X)
               for r in (OWA_CVaR(; w = w_day), ConditionalValueatRisk(; w = w_day),
                         ConditionalValueatRisk())]
@assert isapprox(cvar_values[1], cvar_values[2])

pretty_table(DataFrame("Measure" => ["OWA_CVaR, recent days count more",
                                     "ConditionalValueatRisk, recent days count more",
                                     "ConditionalValueatRisk, equal days"],
                       "Risk" => cvar_values); formatters = [resfmt],
             title = "CVaR of the equal-weight portfolio")

#=
The Gini mean difference corrects for the number of observations, so it must know what kind of weight
it gets. It refuses the plain `Weights` that `eweights` returns. Wrap them in `aweights`, which states
that a weight says how reliable a day is. We minimise the measure with and without the weights.
=#

r_gmd_recent = OWA_GMD(; w = aweights(collect(w_day)))
res_recent = optimise(MeanRisk(; r = r_gmd_recent, opt = opt))

pretty_table(DataFrame(; :assets => rd.nx, :GMD => results[1].w,
                       :GMD_recent_days => res_recent.w); formatters = [resfmt])

#=
Unequal weights work with the approximate and the exact formulation. `SortingNetworkOrderedWeightsArray`
raises an `ArgumentError`, because a sorted return no longer shows which day it came from.

Weights of this kind stand for a number of observations that is rarely whole, and the L-moments are
defined for a whole number. The default of [`OWA_LMoment`](@ref) computes the measure at the two
whole numbers next to it and takes their weighted mean, and `OWA_LMoment(; fractional_count = RoundedCount())` rounds to the nearest one.

## Summary

  - The closed-form functions, such as `owa_gmd`, `owa_tg` and `owa_cvar`, return a weight
    vector that you pass to [`OrderedWeightsArray`](@ref). Building the weights needs no
    solver.
  - `owa_l_moment_crm` with `NormalisedConstantRelativeRiskAversion` sets the weight on the
    worst returns through `g`. With its default `k = 2` it gives the Gini mean difference
    portfolio.
  - `OrderedWeightsArrayRange` measures both tails at once.
  - Observation weights in `w` make some days count more, under the approximate and the exact
    formulation.
=#

#src ## Findings (authoring dogfooding — stripped from rendered docs)
#src - Page runs end-to-end under Kaimon (docs env): all eight closed-form OWA measures, the
#src   default `ApproximateOrderedWeightsArray`, both range variants, the `MaximumRatio` objective,
#src   and the L-moment `g`-sweep solve with Clarabel on the 252-obs / 20-asset slice. No
#src   warnings or deprecations from the solve or from `plot_stacked_bar_composition`.
#src - FIXED (this session): the page previously ended on the L-moment table (sections 4–7 were
#src   table-only). Added a closing `plot_stacked_bar_composition(lcrm_results, rd)` so the page
#src   ends on a visualisation per the ADR-0014 authoring standard.
#src - OBSERVED (not a bug): `MaximumRatio` with `owa_gmd` collapses to ~67% in a single name
#src   (MRK). A dispersion measure in the ratio denominator on this small slice concentrates
#src   hard; worth a sentence in future if it surprises readers, but it is the expected
#src   risk-adjusted-return solution, not a solver artefact.
