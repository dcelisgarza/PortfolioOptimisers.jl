#=
```@meta
Description = "Risk budgeting in PortfolioOptimisers.jl: match per-asset or per-factor risk contributions to a budget, with equal risk contribution as the special case."
```

# [Risk budgeting](@id example-risk-budgeting)

[`RiskBudgeting`](@ref) takes a different stance from [`MeanRisk`](@ref). It does not trade
expected return against risk through an objective function. It divides the risk itself, and
finds the portfolio whose per-asset or per-factor risk contributions come as close to a budget
you supply as they can.

The best-known special case is the equal risk contribution portfolio, or ERC, where every
asset carries the same share of total risk. Risk budgeting extends it to any budget vector,
and to risk measured by any of the risk measures [`MeanRisk`](@ref) accepts.

!!! tip "When to reach for this"
    Reach for risk budgeting when you care about how the risk is divided rather than about the
    trade-off between return and risk. It spreads risk rather than capital, so it avoids the
    concentration a minimum-variance portfolio often shows, and it lets you state a view such as
    "this group of assets carries 30% of the risk". If you want the best return for a given
    amount of risk instead, use [`MeanRisk`](@ref).
=#

using PortfolioOptimisers, PrettyTables
resfmt = (v, i, j) -> begin
    if j == 1
        return v
    else
        return isa(v, Number) ? "$(round(v*100, digits=3)) %" : v
    end
end;

#=
## 1. Data

We use one year of S&P 500 constituents. Section 4 adds the factor returns.
=#

using CSV, TimeSeries, DataFrames

X = TimeArray(CSV.File(joinpath(@__DIR__, "..", "SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
rd = prices_to_returns(X)

#=
Every optimisation below reads the same data, so we compute the prior statistics once with
[`EmpiricalPrior`](@ref) and hand them to each optimiser.
=#

using Clarabel
slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
             settings = Dict("verbose" => false),
             check_sol = (; allow_local = true, allow_almost = true))
pr = prior(EmpiricalPrior(), rd)
opt = JuMPOptimiser(; pe = pr, slv = slv)

#=
We budget variance throughout this example. Any risk measure [`MeanRisk`](@ref) accepts works
here, and the budget divides whichever measure you pass.
=#

r = Variance()
N = length(rd.nx)

#=
## 2. Asset risk budgeting

[`AssetRiskBudgeting`](@ref) divides risk across assets. You pass the budget through the
`rkb` keyword as a [`RiskBudget`](@ref), and the vector does not have to sum to one. The
`formulation` keyword picks the formulation. [`LogRiskBudgeting`](@ref) is a log-barrier and the
default, and [`MixedIntegerRiskBudgeting`](@ref) needs a mixed-integer solver.

We build two budgets. The equal budget gives the ERC portfolio. The linearly
increasing budget asks each asset to carry more of the risk than the asset before it.
=#

rb_eq = RiskBudgeting(; r = r, opt = opt,
                      rba = AssetRiskBudgeting(; rkb = RiskBudget(; val = fill(1.0, N)),
                                               formulation = LogRiskBudgeting()))
rb_inc = RiskBudgeting(; r = r, opt = opt,
                       rba = AssetRiskBudgeting(; rkb = RiskBudget(; val = 1:N),
                                                formulation = LogRiskBudgeting()))

res_eq, res_inc = optimise(rb_eq), optimise(rb_inc)

#=
We compute the realised risk contributions, which you read against the budgets we asked for.
[`factory`](@ref) first gives the risk measure the covariance of the prior.
=#

rf = factory(r, pr)
rc_eq = risk_contribution(rf, res_eq.w, pr.X);
rc_eq ./= sum(rc_eq);
rc_inc = risk_contribution(rf, res_inc.w, pr.X);
rc_inc ./= sum(rc_inc);

pretty_table(DataFrame(; :assets => rd.nx, Symbol("Equal budget weight") => res_eq.w,
                       Symbol("Equal budget risk share") => rc_eq,
                       Symbol("Increasing budget weight") => res_inc.w,
                       Symbol("Increasing budget risk share") => rc_inc);
             formatters = [resfmt])

#=
Read the two risk columns of the table. The equal-budget portfolio carries the same $1/N$
share of variance on every asset. The risk contributions of the increasing-budget portfolio
rise from the first asset to the last.

The bar plot below draws the risk contributions of the equal-budget portfolio.
=#

using StatsPlots

plot_risk_contribution(rf, res_eq, rd)

#=
We draw the same plot for the increasing-budget portfolio.
=#

plot_risk_contribution(rf, res_inc, rd)

#=
## 3. Relaxed risk budgeting

[`RelaxedRiskBudgeting`](@ref) (RRB) replaces the non-convex risk-parity constraint with a
second-order cone relaxation. It uses no logarithm and no integer variable, so a solver
handles it faster, which matters on a large universe. It builds the cone on a square
root of the covariance, so it works on variance alone and takes no `r`. Three algorithms trade
exactness for regularisation: [`BasicRelaxedRiskBudgeting`](@ref),
[`RegularisedRelaxedRiskBudgeting`](@ref), and
[`RegularisedPenalisedRelaxedRiskBudgeting`](@ref).

A relaxation does not hold the target budget as tightly as the exact log-barrier and
mixed-integer formulations of section 2. Where the covariance is ill-conditioned or the budget
is extreme, the realised contributions can sit well away from the target. In exchange the
problem stays convex, so further constraints add to it directly. That suits a risk budget that
is one goal among several. Use [`RiskBudgeting`](@ref) when the budget has to hold.
=#

rba_eq = AssetRiskBudgeting(; rkb = RiskBudget(; val = fill(1.0, N)))
rrb_basic = RelaxedRiskBudgeting(; opt = opt, rba = rba_eq,
                                 relaxation = BasicRelaxedRiskBudgeting())
rrb_reg = RelaxedRiskBudgeting(; opt = opt, rba = rba_eq,
                               relaxation = RegularisedRelaxedRiskBudgeting())
res_b, res_r = optimise(rrb_basic), optimise(rrb_reg)

#=
We print the realised contributions of the two relaxed portfolios next to the exact
log-barrier ERC of section 2. On this data the risk contributions of the relaxed portfolios move
away from the flat $1/N$ target, and two assets, JNJ and MRK, carry the largest shares. Check the
contributions whenever you use a relaxed form.
=#

rc_b = risk_contribution(rf, res_b.w, pr.X);
rc_b ./= sum(rc_b);
rc_r = risk_contribution(rf, res_r.w, pr.X);
rc_r ./= sum(rc_r);

pretty_table(DataFrame(; :assets => rd.nx, Symbol("Log ERC risk") => rc_eq,
                       Symbol("Basic RRB risk") => rc_b,
                       Symbol("Regularised RRB risk") => rc_r); formatters = [resfmt])

#src ## Findings (authoring dogfooding — stripped from rendered docs)
#src - RESOLVED (this session): the RRB concentration vs log RB is NOT a bug. The SOC
#src   formulation is a *relaxation*, so it does not reproduce exact risk parity; in
#src   pathological cases (ill-conditioned covariance, extreme budgets) the realised
#src   contributions deviate noticeably from the flat target. This is now documented in
#src   the section 3 prose and in the `RelaxedRiskBudgeting` docstring (# Notes). The
#src   trade-off is intentional: RRB stays convex and composes with extra constraints,
#src   whereas log-barrier/MIP RB adhere strictly. No formulation fix needed.
#src - ERGO: `AssetRiskBudgeting` takes the formulation via `formulation` (Log/MixedInteger) but
#src   `FactorRiskBudgeting` has no `formulation` field (fields are `re, rkb, sets, off_factor`). The
#src   asymmetry is surprising; a user who learns asset RB cannot transfer the `formulation` habit.
#src - RESOLVED (this session): factor risk budgeting/contribution with a regression
#src   *estimator* requires `rd` at `optimise` (it fits the regression from `rd.X`/`rd.F`),
#src   whereas a precomputed `Regression` *result* needs none. This used to throw a cryptic
#src   `IsNothingError` deep inside `regression`; added a contextual `@argcheck` in
#src   `set_factor_risk_contribution_constraints!` (src/17_Optimisation/05_JuMP/05_FactorRiskContribution.jl)
#src   that explains the estimator-vs-result contract and points to both fixes. Still worth a
#src   regression test asserting the friendly error fires.
#src - PLOT GAP: there is no single plot that overlays target-vs-realised risk contributions
#src   for several portfolios side by side — would make the RRB deviation above obvious.

#=
## 4. Factor risk budgeting

[`FactorRiskBudgeting`](@ref) divides risk across factors rather than assets. It regresses the
asset returns onto the factor returns. It needs the factor returns, and it does not need a
factor prior, so an [`EmpiricalPrior`](@ref) is enough.
=#

F = TimeArray(CSV.File(joinpath(@__DIR__, "..", "Factors.csv.gz")); timestamp = :Date)[(end - 252):end]
rdf = prices_to_returns(price_ingestion(PriceIngestion(), X; F = F))
prf = prior(EmpiricalPrior(), rdf)
optf = JuMPOptimiser(; pe = prf, slv = slv)
Nf = length(rdf.nf)

frb = RiskBudgeting(; r = Variance(), opt = optf,
                    rba = FactorRiskBudgeting(; rkb = RiskBudget(; val = fill(1.0, Nf))))

#=
`re` here is a regression estimator, [`StepwiseRegression`](@ref) by default. An estimator
fits the factor model as the optimiser builds the problem, so you pass the returns data to
[`optimise`](@ref) even though the prior is already computed. Pass a [`Regression`](@ref)
result as `re` instead and the data is not needed. If you leave `rd` out where it is needed,
the error names what is missing.

The field `off_factor` states what happens to the part of the weights with no exposure to any factor. The
default, [`FreeOffFactor`](@ref), leaves it to the solver, and it can then carry risk. With
[`HedgedOffFactor`](@ref) it carries no variance contribution, and with `nothing` the model has no such
part.
=#

res_frb = optimise(frb, rdf)

#=
We print the factor risk contributions. The last row is the off-factor contribution, the risk
that comes from the part of the weights with no exposure to any factor. Read the five factor
rows against the equal $1/N_f$ target.
=#

rfk = factory(Variance(), prf)
frc = factor_risk_contribution(rfk, res_frb.w, prf.X; rd = rdf)
frc ./= sum(frc)

pretty_table(DataFrame(; :factor => [rdf.nf; "Off-factor"], :risk => frc);
             formatters = [resfmt])

plot_factor_risk_contribution(rfk, res_frb, rdf)

#=
## 5. Long and short positions with the mixed-integer form

The log-barrier needs a side for each asset before the solve. The default holds every asset long,
and `LogRiskBudgeting(; z)` states the signs yourself. [`MixedIntegerRiskBudgeting`](@ref) searches
the signs with one or two binary variables for each asset, so it needs a mixed-integer conic
solver. We use Pajarito, with HiGHS for the integer search and Clarabel for the conic problems.
The search is expensive, so we take five assets. We scale the objective with `so`, because the
search can stop in the wrong set of signs when the objective is small, and the docstring says so.

The portfolio can be long and short, up to 10 in each asset. Two views are linear constraints, `XOM`
long and `AAPL` short. A constraint of this kind closes one side of an asset, and the field `held_side`
of the formulation states whether the build finds that side before the solve:

  - [`WeightBoundsHeldSide`](@ref), the default, reads the weight bounds alone. It costs the build
    nothing, and the solver rules out the closed sides during the search.
  - [`LinearRelaxationHeldSide`](@ref) solves small linear programmes in the build and also closes
    the sides that a linear row closes. Give it a linear solver in `slv`.

Both rules reach the same optimum. They differ in the time the build and the search take.

Pajarito can print `Warning: integral solution repeated` on these solves. Its search returned signs
that it had already tried, so it tightens its approximation of the problem in those signs. The
solve still succeeds.
=#

using HiGHS, Pajarito, JuMP

rds = prices_to_returns(X[:AAPL, :JNJ, :MRK, :PG, :XOM])
prs = prior(EmpiricalPrior(), rds)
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
lp_slv = Solver(; name = :highs, solver = HiGHS.Optimizer,
                settings = Dict(MOI.Silent() => true))

opt_ls = JuMPOptimiser(; pe = prs, slv = mip_slv, so = 10_000,
                       wb = WeightBounds(; lb = -10, ub = 10),
                       sbgt = BudgetRange(; lb = 0, ub = 10),
                       sets = UniverseSets(; dict = Dict("nx" => rds.nx)),
                       lcse = LinearConstraintEstimator(; val = ["XOM >= 0", "AAPL <= 0"]))

rules = [WeightBoundsHeldSide(), LinearRelaxationHeldSide(; slv = lp_slv)]
res_ls = [optimise(RiskBudgeting(; r = StandardDeviation(), opt = opt_ls,
                                 rba = AssetRiskBudgeting(;
                                                          formulation = MixedIntegerRiskBudgeting(;
                                                                                                  held_side = rule))),
                   rds) for rule in rules]

#=
The budget is equal by default, so each of the five assets carries a fifth of the risk. Both
rules give the same weights. Only the second rule adds rows for the closed sides, one for `AAPL`
and one for `XOM`.
=#

rfs = factory(StandardDeviation(), prs)
shares = map(res_ls) do res
    rc = risk_contribution(rfs, res.w, prs.X)
    return rc ./ sum(rc)
end
@assert all(isapprox(fill(0.2, 5); atol = 1e-3), shares)
@assert isapprox(res_ls[1].w, res_ls[2].w; rtol = 1e-3)
@assert !haskey(res_ls[1].model, :held_side)
@assert length(constraint_object(res_ls[2].model[:held_side]).func) == 2

pretty_table(DataFrame(; :assets => rds.nx, Symbol("WeightBoundsHeldSide") => res_ls[1].w,
                       Symbol("LinearRelaxationHeldSide") => res_ls[2].w,
                       Symbol("Risk share") => shares[1]); formatters = [resfmt])

#=
## Summary

Risk budgeting sets how the risk is divided, not the trade-off between return and risk.

  - [`AssetRiskBudgeting`](@ref) divides risk across assets. An equal budget gives the ERC
    portfolio, and any other budget states how you want the risk divided.
  - [`MixedIntegerRiskBudgeting`](@ref) finds the signs of a long-short portfolio, with a
    mixed-integer conic solver.
  - [`RelaxedRiskBudgeting`](@ref) is convex and cheaper to solve. Read the realised
    contributions, because a relaxation need not reach exact risk parity.
  - [`FactorRiskBudgeting`](@ref) divides risk across factors instead of assets. Unless `re`
    holds a [`Regression`](@ref) result or the prior carries its own loadings, it needs the
    returns data at optimise time.
=#
