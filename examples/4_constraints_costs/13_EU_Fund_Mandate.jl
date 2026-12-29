#=
```@meta
Description = "An EU fund mandate in PortfolioOptimisers.jl: the UCITS 5/10/40 rule, an ESG floor, a carbon cap, an exclusion list and caps on gross positions."
```

# [An EU fund mandate: UCITS 5/10/40](@id example-eu-fund-mandate)

A fund manager in the European Union asks for a portfolio that meets a mandate. A risk target is
one part of it. This page builds the mandate of a UCITS equity fund, one rule at a time.

  - No issuer holds more than 10 % of the fund, and the issuers over 5 % sum to at most 40 %.
    This is the "5/10/40 rule" of the UCITS directive, 2009/65/EC.
  - The weighted ESG score of the fund has a floor.
  - The weighted carbon intensity of the fund has a cap.
  - Some names are on an exclusion list, so the fund holds none of them.

The last section turns to a long-short book and caps its gross, long and short positions.

The page shows how to state each rule in the library. It is not legal advice, and it does not
cover every rule of the directive.

!!! tip "When to reach for this"
    Reach for it when a mandate limits issuers, scores per asset or the size of positions. The
    limit on the sum of the large positions is not a linear constraint, because it depends on which
    positions are large.
=#

using PortfolioOptimisers, CSV, TimeSeries, DataFrames, PrettyTables, Clarabel, HiGHS,
      Pajarito, JuMP, LinearAlgebra, StatsPlots

resfmt = (v, i, j) -> begin
    return if j == 1
        v
    else
        isa(v, AbstractFloat) ? "$(round(v * 100, digits = 3)) %" : v
    end
end;

#=
## 1. Data, issuers and scores

We take one year of returns of 20 S&P 500 stocks. A mandate needs three more inputs per asset: its
issuer, its ESG score and its carbon intensity.

The ESG scores and the carbon intensities below are invented for this page. They say nothing about
these companies. In practice they come from your data provider.

Each ticker here has its own issuer. To show how the rule counts an issuer with two securities, we
treat `KO` and `PEP` as two securities of one issuer. They are not, and the list of issuers is
yours to give.
=#

X = TimeArray(CSV.File(joinpath(@__DIR__, "..", "SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
rd = prices_to_returns(X)
pr = prior(EmpiricalPrior(), rd)
N = length(rd.nx)

esg = [81.0, 59, 67, 75, 80, 59, 65, 81, 51, 69, 77, 65, 76, 80, 66, 84, 77, 85, 86, 68]
carbon = [40.0, 31, 161, 111, 102, 227, 70, 168, 56, 94, 276, 55, 318, 163, 313, 384, 123,
          166, 35, 113]
issuer = replace(rd.nx, "PEP" => "KO")

pretty_table(DataFrame(; :assets => rd.nx, :issuer => issuer, :ESG => Int.(esg),
                       :carbon => Int.(carbon)))

#=
The names and groups that the rules use go in one [`UniverseSets`](@ref). The key `"nx_issuer"`
holds the issuer of each asset, and `"excluded"` is the exclusion list. The two entries of
`"sustainability"` name the two scores, and section 3 uses them.
=#

sets = UniverseSets(;
                    dict = Dict("nx" => rd.nx, "nx_issuer" => issuer,
                                "excluded" => ["CVX", "RRC", "XOM"],
                                "sustainability" => ["ESG", "Carbon"]))

slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
             settings = Dict("verbose" => false),
             check_sol = (; allow_local = true, allow_almost = true))

#=
The minimum-variance portfolio with no mandate puts more than a third of the fund in one stock.
[`concentration_margins`](@ref) checks any weight vector against a rule. It returns the margin of
each position over the cap, `cap`, and the margin of the sum of the positions over the threshold
over its limit, `total`. The rule holds when every margin is at most zero, so this portfolio breaks
it twice.
=#

res_free = optimise(MeanRisk(; opt = JuMPOptimiser(; pe = pr, slv = slv)))

ucits = ConcentrationLimitEstimator(;
                                    smtx = AssetSetsMatrixEstimator(; group = "nx_issuer"))
margins_free = concentration_margins(ucits, res_free.w; sets = sets)
@assert maximum(margins_free.cap) > 0 && margins_free.total > 0
(; largest_over_cap = maximum(margins_free.cap), sum_over_limit = margins_free.total)

#=
## 2. The exclusion list

An excluded name gets an upper weight bound of zero. [`WeightBoundsEstimator`](@ref) takes a group
name, so one entry covers the whole list. Every other asset keeps the default bounds, `0` and `1`.
=#

exclusions = WeightBoundsEstimator(; ub = Dict("excluded" => 0.0))

res_excl = optimise(MeanRisk(;
                             opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                                                 wb = exclusions)))
excluded = findall(in(sets.dict["excluded"]), rd.nx)
@assert all(abs.(res_excl.w[excluded]) .< 1e-6)

#=
## 3. The ESG floor and the carbon cap

The weighted ESG score of a portfolio is the dot product of the scores and the weights, and so is
the weighted carbon intensity. Both are linear in the weights, so each is a linear constraint and
needs no custom term in the model. The
[factor exposure constraint](@ref example-factor-exposure-constraints) states it by name. Its
loadings are a matrix with one row per asset and one column per factor, and nothing asks for the
loadings to come from a regression. We put the two scores in the columns of a [`Regression`](@ref),
and write the rows in the names `ESG` and `Carbon`.

A [`FactorSpace`](@ref) resolves the names against the factor axis of its loadings by default:
`tfkey` for a [`Regression`](@ref), and `cfkey` for a [`CrossSectionalFactorModel`](@ref). The
`key` of the [`LinearConstraintEstimator`](@ref) names another entry of the
[`UniverseSets`](@ref), here `"sustainability"`. Thus the factor axis stays free for the factors
of a prior, and the scores of the mandate need no factor axis.
=#

scores = Regression(; M = hcat(esg, carbon), b = zeros(N))
sustainability = ExposureConstraintEstimator(;
                                             lce = LinearConstraintEstimator(;
                                                                             val = ["ESG >= 73",
                                                                                    "Carbon <= 140"],
                                                                             key = "sustainability"),
                                             space = FactorSpace(; re = scores))

res_esg = optimise(MeanRisk(;
                            opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                                                wb = exclusions, lcse = sustainability)))
@assert dot(esg, res_esg.w) >= 73 - 1e-6 && dot(carbon, res_esg.w) <= 140 + 1e-6

#=
A [`LinearConstraint`](@ref) with the two score rows in its matrix states the same two rules,
without names.

## 4. The 5/10/40 rule

[`ConcentrationLimitEstimator`](@ref) holds the rule. Its defaults are the UCITS numbers: the
threshold `t = 0.05`, the cap `c = 0.1` and the limit `s = 0.4` of the sum of the positions over
the threshold. The `smtx` field says what a position is.
[`AssetSetsMatrixEstimator`](@ref) groups the assets by the key `"nx_issuer"`, so the rule applies
to issuers, as the directive states it. We pass the rule to the `conc` keyword.

The default form, [`ExactConcentration`](@ref), uses one binary variable for each position, so it
needs a mixed-integer solver. We use Pajarito, with HiGHS for the integer search and Clarabel for
the conic problems.
=#

mip_slv = Solver(; name = :pajarito,
                 solver = optimizer_with_attributes(Pajarito.Optimizer, "verbose" => false,
                                                    "oa_solver" =>
                                                        optimizer_with_attributes(HiGHS.Optimizer,
                                                                                  MOI.Silent() =>
                                                                                      true,
                                                                                  "mip_feasibility_tolerance" =>
                                                                                      1e-9),
                                                    "conic_solver" =>
                                                        optimizer_with_attributes(Clarabel.Optimizer,
                                                                                  "verbose" =>
                                                                                      false)),
                 check_sol = (; allow_local = true, allow_almost = true))

res_fund = optimise(MeanRisk(;
                             opt = JuMPOptimiser(; pe = pr, slv = mip_slv, sets = sets,
                                                 wb = exclusions, lcse = sustainability,
                                                 conc = ucits)))

#=
We check the whole mandate on the result: no issuer over 10 %, the issuers over 5 % at most 40 %
together, the two scores inside their limits and no excluded name. A solver holds the rule to its
own tolerance, so the check allows an excess of `1e-6`, and `tol` keeps a position at the
threshold, to that tolerance, out of the sum.
=#

margins = concentration_margins(ucits, res_fund.w; sets = sets, tol = 1e-6)
large = margins.position[margins.position .> 0.05 + 1e-6]
@assert maximum(margins.position) <= 0.1 + 1e-6
@assert sum(large) <= 0.4 + 1e-6
@assert length(large) == 4
@assert dot(esg, res_fund.w) >= 73 - 1e-6 && dot(carbon, res_fund.w) <= 140 + 1e-6
@assert all(abs.(res_fund.w[excluded]) .< 1e-6)

(; largest_issuer = maximum(margins.position), large_issuers = sum(large),
 esg = dot(esg, res_fund.w), carbon = dot(carbon, res_fund.w))

#=
The table compares the weights of three portfolios of this page. `KO` and `PEP` count as one
position of the rule, so their weights add up in the check.

The mandate leaves the optimiser little room. The fund has 16 issuers. The issuers over 5 % hold
at most 40 % together, and each of the others holds at most 5 %. Only four issuers at 10 % and
twelve at 5 % sum to 100 %, so the optimiser chooses which four issuers hold 10 %.
=#

pretty_table(DataFrame(; :assets => rd.nx, :no_mandate => res_free.w,
                       :exclusions_and_scores => res_esg.w, :full_mandate => res_fund.w);
             formatters = [resfmt])

plot_stacked_bar_composition([res_free, res_esg, res_fund], rd;
                             xticks = (1:3,
                                       ["No mandate", "No concentration rule",
                                        "Full mandate"]))

#=
## 5. A form with no integer variables

[`SumLargestConcentration`](@ref) states the rule with linear rows only. It caps the sum of the
``k = \lceil s / t \rceil`` largest positions at `s`, which is `k = 8` positions for 5/10/40. Every
portfolio that meets this form meets the rule, but some portfolios that meet the rule do not meet
the form. It suits a solver with no integer variables, a large universe, or a walk-forward with
many solves.

The form needs enough positions. The 8 largest sum to at most 40 %, so each of the others holds at
most 5 %. A fund then needs at least 20 positions to be fully invested. Our mandate leaves 16
issuers, so the form has no solution there. We compare the two forms on all 20 stocks instead,
with the rule alone and each stock as its own issuer. The only portfolio that meets the linear form
holds 5 % of each stock, and the exact form finds a portfolio with less variance.
=#

rule_exact = ConcentrationLimitEstimator()
rule_linear = ConcentrationLimitEstimator(; formulation = SumLargestConcentration())
res_exact = optimise(MeanRisk(;
                              opt = JuMPOptimiser(; pe = pr, slv = mip_slv,
                                                  conc = rule_exact)))
res_linear = optimise(MeanRisk(;
                               opt = JuMPOptimiser(; pe = pr, slv = slv,
                                                   conc = rule_linear)))
variances = [expected_risk(Variance(), r.w, pr) for r in (res_exact, res_linear)]
@assert variances[1] < variances[2]
@assert all(isapprox(0.05; atol = 1e-6), res_linear.w)
@assert concentration_margins(rule_exact, res_linear.w; tol = 1e-6).total <= 1e-6

pretty_table(DataFrame(; :form => ["ExactConcentration", "SumLargestConcentration"],
                       :variance => variances))

#=
## 6. Caps on gross, long and short positions

A UCITS fund can take short positions through derivatives. To show the caps, we leave the mandate
and build a long-short portfolio with weights between ``-30\,\%`` and ``30\,\%``, a short budget
of 30 %, and the ratio of return to risk as the objective.

A row in `lcse` applies to the net weight of its group, so a long position and a short position
cancel. [`PositionConstraintEstimator`](@ref) applies the same rows to another reading of the
weights, which its field `pos` states: [`GrossPosition`](@ref), the default, counts both sides,
[`LongPosition`](@ref) the long side, [`ShortPosition`](@ref) the short side and
[`NetPosition`](@ref) the weight.
=#

sets_ls = UniverseSets(;
                       dict = Dict("nx" => rd.nx, "tech" => ["AAPL", "AMD", "MSFT"],
                                   "pharma" => ["JNJ", "LLY", "MRK", "PFE"]))

function long_short(lcse)
    opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets_ls,
                        wb = WeightBounds(; lb = -0.3, ub = 0.3), sbgt = 0.3, bgt = 1,
                        lcse = lcse)
    return optimise(MeanRisk(; obj = MaximumRatio(), opt = opt), rd)
end

pharma_cap = LinearConstraintEstimator(; val = "pharma <= 0.3")
res_net = long_short(pharma_cap)
res_gross = long_short(PositionConstraintEstimator(; lce = pharma_cap))
res_short = long_short(PositionConstraintEstimator(;
                                                   lce = LinearConstraintEstimator(;
                                                                                   val = "tech <= 0.05"),
                                                   pos = ShortPosition()))

pharma = findall(in(sets_ls.dict["pharma"]), rd.nx)
tech = findall(in(sets_ls.dict["tech"]), rd.nx)
gross_of(w, i) = sum(abs, w[i])
short_of(w, i) = -sum(min.(w[i], 0))

@assert sum(res_net.w[pharma]) <= 0.3 + 1e-5
@assert gross_of(res_net.w, pharma) > 0.4
@assert gross_of(res_gross.w, pharma) <= 0.3 + 1e-5
@assert short_of(res_short.w, tech) <= 0.05 + 1e-5

pretty_table(DataFrame(; :constraint => ["net pharma", "gross pharma", "short tech"],
                       :pharma_net =>
                           [sum(r.w[pharma]) for r in (res_net, res_gross, res_short)],
                       :pharma_gross =>
                           [gross_of(r.w, pharma) for r in (res_net, res_gross, res_short)],
                       :tech_short =>
                           [short_of(r.w, tech) for r in (res_net, res_gross, res_short)]);
             formatters = [resfmt])

#=
Under the net row, the pharmaceutical group meets the 30 % cap on its net weight while its gross
position is much larger. The gross cap limits what the group holds on both sides together, and the
short cap limits the short positions of the technology group alone.

A cap with non-negative coefficients, such as these, holds on the weights that the optimiser
returns. For a floor, an equality or a row with a negative coefficient, set `xbgt = true`, as
the docstring of [`PositionConstraintEstimator`](@ref) explains.

## Summary

  - An exclusion list is an upper bound of zero on a group, with
    [`WeightBoundsEstimator`](@ref).
  - A score per asset, such as an ESG score or a carbon intensity, is a linear constraint.
    [`ExposureConstraintEstimator`](@ref) states it by name, with the scores as loadings.
  - [`ConcentrationLimitEstimator`](@ref) states the 5/10/40 rule per issuer, exactly with a
    mixed-integer solver, or with linear rows and [`SumLargestConcentration`](@ref).
    [`concentration_margins`](@ref) checks any portfolio against it.
  - [`PositionConstraintEstimator`](@ref) caps the gross, long or short position of a row.
=#
