#=
```@meta
Description = "Constraints and costs as keywords of JuMPOptimiser, with one minimal call each for weight bounds, groups, factor exposures, turnover and fees."
```

# [Constraints and costs](@id user-guide-constraints-and-costs)

A real mandate has constraints. You cap the weight of one asset, hold a sector inside a band, limit
how much you trade at each rebalance, and pay fees. In `PortfolioOptimisers.jl` these are keywords
of the [`JuMPOptimiser`](@ref). The `JuMPOptimiser` holds the constraints and the costs, and the
optimiser that takes it, such as `MeanRisk`, holds the objective. This page shows the common ones
with one minimal call each. For the others, see the
[constraints and costs examples](@ref example-budget-constraints).

We compute one empirical prior. Every call but the factor call uses it, and every `MeanRisk`
call but the one of section 2.1 and the two of the fee section minimises the risk. You can then
compare the portfolio under each constraint with the same base portfolio.
=#

using PortfolioOptimisers, CSV, TimeSeries, DataFrames, PrettyTables, Clarabel, StatsPlots

resfmt = (v, i, j) -> begin
    return if j == 1
        v
    else
        isa(v, AbstractFloat) ? "$(round(v*100, digits=3)) %" : v
    end
end;

X = TimeArray(CSV.File(joinpath(@__DIR__, "../examples/SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
rd = prices_to_returns(X)
pr = prior(EmpiricalPrior(), rd)

slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
             settings = Dict("verbose" => false),
             check_sol = (; allow_local = true, allow_almost = true))

res_base = optimise(MeanRisk(; obj = MinimumRisk(),
                             opt = JuMPOptimiser(; pe = pr, slv = slv)))

#=
## 1. Weight bounds

[`WeightBounds`](@ref) sets a lower and an upper bound on the weight of each asset, through the
`wb` keyword. The default is `lb = 0` and `ub = 1`, a long-only portfolio. A lower `ub` spreads
the weight over more assets, because no asset can hold more than the bound.
=#

res_cap = optimise(MeanRisk(; obj = MinimumRisk(),
                            opt = JuMPOptimiser(; pe = pr, slv = slv,
                                                wb = WeightBounds(; lb = 0.0, ub = 0.10))))

#=
The budget, the sum of the weights, is the `bgt` keyword, `1.0` by default. With
[`BudgetRange`](@ref) and a separate short budget `sbgt`, you can build a long-short portfolio or a
leveraged portfolio. See
[Budget Constraints](@ref example-budget-constraints).

## 2. Linear and group constraints

You write a group constraint or a linear constraint as a string over a [`UniverseSets`](@ref),
and you pass it to `lcse` in a [`LinearConstraintEstimator`](@ref). Views use the same syntax.
Name a group, then bound it. We require the tech group to hold at least 15% of the weight. The
minimum-risk portfolio gives it almost none.
=#

sets = UniverseSets(; dict = Dict("nx" => rd.nx, "tech" => ["AAPL", "AMD", "MSFT"]))
res_grp = optimise(MeanRisk(; obj = MinimumRisk(),
                            opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                                                lcse = LinearConstraintEstimator(;
                                                                                 val = ["tech >= 0.15"]))))

#=
The same `lcse` takes a bound on one asset, such as `"AAPL <= 0.1"`, and a bound between two
assets, such as `"MSFT >= AMD"`. For constraints built from the hierarchy of the assets, see
[Phylogeny and Centrality](@ref example-phylogeny-and-centrality-constraints).

### 2.1 Caps on gross, long and short positions

A row of `lcse` applies to the net weight of its group, so a long position and a short position
cancel. [`PositionConstraintEstimator`](@ref) applies the same rows to another reading of the
weights, which its field `pos` states. [`GrossPosition`](@ref), the default, counts both sides,
[`LongPosition`](@ref) the long side, [`ShortPosition`](@ref) the short side and
[`NetPosition`](@ref) the weight. We cap the gross position of the technology group of a long-short
portfolio at 20 %.
=#

res_pos = optimise(MeanRisk(; obj = MaximumRatio(),
                            opt = JuMPOptimiser(; pe = pr, slv = slv, sets = sets,
                                                wb = WeightBounds(; lb = -0.3, ub = 0.3),
                                                sbgt = 0.3,
                                                lcse = PositionConstraintEstimator(;
                                                                                   lce = LinearConstraintEstimator(;
                                                                                                                   val = "tech <= 0.2")))))
tech = findall(in(["AAPL", "AMD", "MSFT"]), rd.nx)
@assert sum(abs, res_pos.w[tech]) <= 0.2 + 1e-5
(; net = sum(res_pos.w[tech]), gross = sum(abs, res_pos.w[tech]))

#=
A cap with non-negative coefficients holds on the weights that the optimiser returns. For a floor,
an equality or a row with a negative coefficient, set `xbgt = true`, as the docstring explains.

### 2.2 Concentration limits

A concentration rule caps each position at `c`, and limits the sum of the positions over the
threshold `t` to `s`. The UCITS 5/10/40 rule is the default of
[`ConcentrationLimitEstimator`](@ref): `t = 0.05`, `c = 0.1`, `s = 0.4`. The sum depends on which
positions are over `t`, so no linear constraint states it. The rule goes in the `conc` keyword.

  - `set` says what a position is. With `nothing`, each asset is a position.
    [`AssetSetsMatrixEstimator`](@ref) groups the assets by a key of the sets, such as the issuer
    of each asset, and its field `on` limits the rule to the assets or groups that it names.
  - `pos` says how a short position counts: [`GrossPosition`](@ref), the default,
    [`NetPosition`](@ref), [`LongPosition`](@ref) or [`ShortPosition`](@ref).
  - `formulation` says how the model states the rule. [`ExactConcentration`](@ref), the default, needs a
    mixed-integer solver. [`SumLargestConcentration`](@ref) uses linear rows only, and it is
    stricter than the rule.

We use the linear form, so that a continuous solver can solve it. With the default numbers, its
only portfolio on these 20 stocks holds 5 % of each, so we loosen them: no stock over 15 %, and
the stocks over 8 % at most 40 % together.
=#

rule = ConcentrationLimitEstimator(; t = 0.08, c = 0.15,
                                   formulation = SumLargestConcentration())
res_conc = optimise(MeanRisk(; obj = MinimumRisk(),
                             opt = JuMPOptimiser(; pe = pr, slv = slv, conc = rule)))

#=
[`concentration_margins`](@ref) checks any weight vector against a rule, so it also checks the
portfolio of an optimiser that takes no such rule. A rule holds when every margin is at most zero.
The inverse volatility portfolio of this universe holds many positions over 5 %, so it breaks the
default rule, and the portfolio above meets its own rule.
=#

res_iv = optimise(InverseVolatility(; pe = pr), rd)
margins_iv = concentration_margins(ConcentrationLimitEstimator(), res_iv.w)
margins_conc = concentration_margins(rule, res_conc.w; tol = 1e-6)
@assert margins_iv.total > 0
@assert maximum(margins_conc.cap) <= 1e-6 && margins_conc.total <= 1e-6
(; inverse_volatility = margins_iv.total, constrained = margins_conc.total)

#=
The field `on` gives one rule per class of issuer. Here the rule sees the technology names alone,
so it has three positions. A clustering or a naive optimiser takes the rule through the block of a
weight finaliser (section 8). The [EU fund mandate example](@ref example-eu-fund-mandate) builds a
full mandate with an issuer cap, an exclusion list and caps on ESG scores and carbon intensity.
=#

sets_issuer = UniverseSets(;
                           dict = Dict("nx" => rd.nx, "nx_issuer" => rd.nx,
                                       "tech" => ["AAPL", "AMD", "MSFT"]))
rule_tech = ConcentrationLimitEstimator(;
                                        smtx = AssetSetsMatrixEstimator(;
                                                                        group = "nx_issuer",
                                                                        on = "tech"))
@assert length(concentration_margins(rule_tech, res_iv.w; sets = sets_issuer).position) == 3

#=
## 3. Factor exposure constraints

A mandate often names factors and not assets, as in "at most 10% momentum" or "no net exposure
to value". Such a constraint bounds the factor exposures of the portfolio, `w_f = Mᵀw`, where `M`
is the matrix of loadings that a factor model computes.

Put a [`LinearConstraintEstimator`](@ref) in an [`ExposureConstraintEstimator`](@ref), and set its
`space` keyword to [`FactorSpace`](@ref). The keyword has no default. The names in the
constraint must be factor names of the loadings. For a time-series regression, these are the
names that a [`UniverseSets`](@ref) holds under `tfkey`, `"nf"` by default. When the estimator
builds the constraint, it multiplies each row by the loadings. The optimiser then receives an
ordinary constraint on the asset weights, which you can combine with every other constraint on
this page.

The constraint needs loadings, and the loadings need factor data. [`prices_to_returns`](@ref)
takes no factor prices, so we give them to [`price_ingestion`](@ref) as `F`. By default the
loadings come from the prior, so the prior must be a [`FactorPrior`](@ref) and not an
[`EmpiricalPrior`](@ref). If the prior has no loadings, the constraint throws an error, and it
does not drop the row. `FactorSpace(; re = <a fitted Regression>)` fixes the loadings.
`FactorSpace(; re = StepwiseRegression())` fits them when the prior has none, so the constraint
works on any prior. The
[factor exposure example](@ref example-factor-exposure-constraints) gives
the order in which these sources apply.
=#

Fac = TimeArray(CSV.File(joinpath(@__DIR__, "../examples/Factors.csv.gz"));
                timestamp = :Date)[(end - 252):end]
rd_f = prices_to_returns(price_ingestion(PriceIngestion(), X; F = Fac))
sets_f = UniverseSets(; dict = Dict("nx" => rd_f.nx, "nf" => rd_f.nf))

res_fac = optimise(MeanRisk(; obj = MinimumRisk(),
                            opt = JuMPOptimiser(; pe = FactorPrior(), slv = slv,
                                                sets = sets_f,
                                                lcse = ExposureConstraintEstimator(;
                                                                                   lce = LinearConstraintEstimator(;
                                                                                                                   val = "MTUM >= 0.2"),
                                                                                   space = FactorSpace()))),
                   rd_f)

#=
We compute the factor exposures of the result with the loadings on its prior, which are the
loadings that the optimiser used. The `MTUM` row shows the floor of the constraint.
=#

pretty_table(DataFrame("Factor" => rd_f.nf,
                       "Exposure" => transpose(res_fac.jor.pr.rr.M) * res_fac.w);
             formatters = [resfmt], title = "Realised factor exposures")

#=
Pass the prior estimator, not a computed prior. Then the optimiser builds the constraint again
inside each cross-validation fold, with the loadings that the fold fitted. A row that you compute by
hand once does not match the loadings of the later folds, and the factor exposure example measures
how far it moves. That page also covers groups of factors, factor rows mixed with asset rows, and
the constraints that have no factor form.

A constraint has a factor form only if it is a linear row in `w`. Cardinality, thresholds,
turnover, tracking error and fees have none. Weight bounds have none either, because `wb` takes a
box on each asset and no linear rows. To bound a factor exposure from both sides, write the two
rows through `lcse`. To track a factor, you need no factor form. [`ReturnsTracking`](@ref) takes
the return series of a benchmark, and the return series of a factor is a column of the factor
matrix.

### 3.1 Dependency exposure constraints

A mandate can also name a dependency, as in "at most 20 % of the portfolio may depend on crude
oil". An [`ExogenousGraph`](@ref) states such dependencies: an edge from `A` to `B` states that
`A` depends on `B`, and a node can be an entity that is not an asset, such as an industry. The
returns data holds the graph by name. The dependency exposure of the portfolio to a node is the
weight of the node itself, when it is an asset, plus the weight of each held asset that a path of
edges takes to the node.

[`DependencySpace`](@ref) in the `space` keyword of the [`ExposureConstraintEstimator`](@ref)
reads a constraint written in node names as a constraint on the asset weights, as
[`FactorSpace`](@ref) does for factor names. [`dependency_exposure`](@ref) measures the exposure
of a Result with the same graph, and the keyword `dependency` of [`portfolio_report`](@ref) adds
it to a report. We build a small graph of the inputs of the consumer firms, and cap their
exposure to crude oil. The list of nodes holds every asset, so an asset with no edge is a node
with no dependency. A held asset that is not a node of the graph would make
[`dependency_exposure`](@ref) warn, and put its weight in a row `(none)` that reaches no node.
=#

edges_d = [("WMT", "Logistics", 0.3), ("HD", "Logistics", 0.4), ("BBY", "Logistics", 0.3),
           ("KO", "Packaging", 0.4), ("PEP", "Packaging", 0.3), ("PG", "Packaging", 0.3),
           ("Logistics", "CrudeOil", 0.6), ("Packaging", "CrudeOil", 0.3)]
rd_d = ReturnsResult(; nx = rd.nx, X = rd.X, ts = rd.ts, ng = ["inputs"],
                     G = [ExogenousGraph(;
                                         nodes = vcat(rd.nx,
                                                      ["Logistics", "Packaging",
                                                       "CrudeOil"]), edges = edges_d)])
sets_d = UniverseSets(; dict = Dict("nx" => rd.nx))
res_dep = optimise(MeanRisk(; obj = MinimumRisk(),
                            opt = JuMPOptimiser(; slv = slv, sets = sets_d,
                                                lcse = ExposureConstraintEstimator(;
                                                                                   lce = LinearConstraintEstimator(;
                                                                                                                   val = "CrudeOil <= 0.2"),
                                                                                   space = DependencySpace(;
                                                                                                           ng = "inputs")))),
                   rd_d)

#=
Of the consumer firms in the graph, the base portfolio holds `KO`, `PEP`, `PG` and `WMT`, and
close to a third of it depends on crude oil through packaging and logistics. The capped portfolio holds at most 20 %. The space reads the
graph in force at the last row of the returns, so each fold of a walk-forward caps the exposure
on its own graph. See [Exogenous graphs](@ref example-exogenous-graphs) for the reach, the
direction of the edges, a graph that changes over time and the section of the report.
=#

dex = DependencyExposure(; ng = "inputs")
function oil_exposure(res)
    df = DataFrame(dependency_exposure(res, rd_d, dex))
    return only(df.total[df.node .== "CrudeOil"])
end
@assert oil_exposure(res_dep) <= 0.2 + 1e-6
(oil_exposure(res_base), oil_exposure(res_dep))

#=
## 4. Turnover

Trading limits and costs are keywords too. [`Turnover`](@ref) (`tn`) bounds how far the weight of
each asset can move from a reference portfolio `w`, which is usually the portfolio that you hold.
`val` is the largest change for each asset. We use the equal-weighted portfolio as the portfolio
that you hold, and we bound the change of each asset at 0.02.
=#

w_held = fill(inv(length(rd.nx)), length(rd.nx))
res_tn = optimise(MeanRisk(; obj = MinimumRisk(),
                           opt = JuMPOptimiser(; pe = pr, slv = slv,
                                               tn = Turnover(; w = w_held, val = 0.02))))

#=
The reference holds 5% in each of the 20 assets, so each weight of the result stays between 3% and
7%. The base portfolio holds about 37% in one asset, and the bound keeps that asset at 7% or less.
The `Turnover` column of the table at the end shows the result. A larger `val` lets the result move
further from the reference, towards the base portfolio. If the reference is the optimum of the same
problem, the bound changes almost nothing, because the optimum is already inside it.

## 5. Fees

[`Fees`](@ref) (`fees`) charges a fee in each period on the positions that you hold, at one rate
on the long weights and at another on the short weights, with optional fixed fees. It can also
charge a fee on the traded weights. The optimiser subtracts the fees from the expected return,
which a return objective and a return floor use, and from the return of each period, which a risk
measure such as [`ConditionalValueatRisk`](@ref) uses. The variance, the default risk measure of
`MeanRisk`, uses neither, and a fee does not change the `MinimumRisk` portfolios of this page. The
minimal form sets `l`, the rate on the long weights.
We maximise the ratio of return to risk with [`MaximumRatio`](@ref) two times, first with no fee and
then with a rate of 0.1% on the long weights. The two portfolios differ only by the fee.
=#

res_ratio = optimise(MeanRisk(; obj = MaximumRatio(; rf = 4.2 / 100 / 252),
                              opt = JuMPOptimiser(; pe = pr, slv = slv)))
res_fee = optimise(MeanRisk(; obj = MaximumRatio(; rf = 4.2 / 100 / 252),
                            opt = JuMPOptimiser(; pe = pr, slv = slv,
                                                fees = Fees(; l = 0.001))))

#=
The portfolio is long only and fully invested, so a fee on the long weights costs 0.1% in each
period whatever the weights are. It has the effect of a higher risk-free rate. Both portfolios hold
MRK and XOM, and the fee moves about 21% of the weight from MRK to XOM.

The `l1` and `l2` keywords add an L1 or an L2 penalty on the weights, which you can use in place
of a hard limit on the turnover or on the positions. The `l2c` keyword is a hard constraint, a
ceiling on the 2-norm of the weights, which sets a lower limit on the number of effective assets.
See [Regularisation](@ref example-regularisation). The `tr` keyword takes
a [`TrackingError`](@ref) to a benchmark. See
[Turnover and Tracking](@ref example-turnover-and-tracking).

## 6. Custom objectives and constraints

A mandate can need something that no keyword covers, such as a preference for each asset from a
factor score, or a relation between weights that is not a linear bound. Two keywords of
[`JuMPOptimiser`](@ref) let you write it directly into the JuMP model:

  - `cobj` takes an [`AbstractCustomJuMPObjective`](@ref). You implement
    [`add_custom_objective_term!`](@ref) to add a term for a preference, and you add the term with
    [`add_to_objective_penalty!`](@ref).
  - `ccnt` takes an [`AbstractCustomJuMPConstraint`](@ref). You implement [`add_custom_constraint!`](@ref)
    to add a constraint to the model.

Each keyword takes one estimator or a vector of estimators, and each function dispatches on the
type of the estimator. The constraint function takes `(model, ccnt, optimiser, attrs)`. The
objective function also takes the [`AbstractObjectiveFunction`](@ref), before the estimator,
`(model, obj, cobj, optimiser, attrs)`. If you define a subtype and no method for it, the
optimiser throws an error when it builds the model.

The library adds a custom objective term to the objective penalty, which enters the objective with
the sign that makes the objective worse, for a minimisation and for a maximisation. You write a
cost as a positive contribution and a reward as a negative contribution. One definition is correct
under every objective, [`MaximumRatio`](@ref) included. The
[custom objectives and constraints example](@ref example-custom-objectives-and-constraints)
builds a momentum tilt and a momentum floor. It also shows the two values of the model that a
constraint written by hand needs. [`get_constraint_scale`](@ref) returns the scale of the
constraints, and [`get_k`](@ref) returns the variable `k`, which rescales the weights under a ratio
objective.

### Writing a hook under a variable `k`

[`MaximumRatio`](@ref) and [`RiskBudgeting`](@ref) solve for the scaled weights `y = k w`, and
[`get_w`](@ref) returns `y`. The library divides by `k` after the solve, so a hook has to state
its row or its term in a form that holds on the reported weights `w = y / k`. Under every other
objective `k` is the number 1, and these rules change nothing.

 1. **A constraint is a perspective.** Write the row in conic form, then multiply the constant
    part of each cone argument by [`get_k`](@ref). An affine row `a' * w <= b` is
    `a' * y <= b * k`. A row `‖w‖² <= c` is `[sqrt(c) * k; y] in SecondOrderCone()`. The
    recipe "multiply the constant bound by `k`" gives `‖y‖² <= c * k`, which is `‖w‖² <= c / k`
    and is wrong.
 2. **An objective term is a perspective too.** A term `f(w)` becomes `k f(y / k)`. A constant
    `c` becomes `c * k_e`, an affine term needs nothing, and `‖w‖²` becomes `‖y‖² / k_e`, which
    you state as a rotated second-order cone. Here `k_e` is [`effective_k`](@ref), which is
    `get_k` under [`MaximumRatio`](@ref) and the number 1 under [`RiskBudgeting`](@ref). Use
    `effective_k` in a term and `get_k` in a constraint.
 3. **A binary that gates a scaled row needs the gate `g = b k`.** Do not write
    `b * get_k(model)`, which is bilinear and which a conic mixed-integer solver refuses, and
    do not write a bare `M * b`, which is wrong whenever `k` is not 1. Call
    [`declare_mip_gate!`](@ref) with an [`AssetMIPSpace`](@ref) of your own prefix. It returns
    `(z, g)`. Write the gated rows on `g` and count the binaries with `z`. Pass the largest
    coefficient of your rows on the gate as its last argument `s`. The check of a leaked gate
    reads it as the scale of the gate.
 4. **A variable that the hook creates cannot carry its own bound or integrality.** A bound in
    `@variable(model, 0 <= t[1:N] <= 0.05)` bounds the scaled `t`. Write the bound as the row
    `t .<= 0.05 * get_k(model)`. An integer variable, such as a lot count, cannot be scaled by
    a variable `k`, because the row would need `n * k`. The library does not refuse such a
    variable, so the choice is yours.
=#

#=
## 7. Comparing the effect

The table and the plot compare the six portfolios. The first four minimise the risk with the
same prior, so a difference between them comes from the constraint. The last two maximise the
ratio of return to risk, and they differ only by the fee.
=#

results = [res_base, res_cap, res_grp, res_tn, res_ratio, res_fee]
labels = ["Base", "Cap 10%", "Tech ≥ 15%", "Turnover", "Max ratio", "Max ratio, fees"]

pretty_table(DataFrame(["Asset" => rd.nx,
                        [labels[i] => results[i].w for i in eachindex(results)]...]);
             formatters = [resfmt], title = "Weights of the six portfolios")

plot_stacked_bar_composition(results, rd; xticks = (1:length(labels), labels))

#=
## 8. Constraints on a clustering or a naive optimiser

A clustering optimiser, such as [`HierarchicalRiskParity`](@ref), and a naive optimiser, such as
[`InverseVolatility`](@ref), solve no programme, so they take no constraint keyword. Their `wf`
keyword takes a weight finaliser, which moves the weights of the formula after the fit.
[`JuMPWeightFinaliser`](@ref) takes every constraint keyword of a [`JuMPOptimiser`](@ref), and
solves for the weights nearest to the weights of the formula that meet them. Its `obj` keyword
states the distance, such as [`EntropicProjection`](@ref). The optimiser keeps the weight bounds
`wb` and the `sets`. We give the hierarchical risk parity portfolio the tech floor of section 2.
=#

res_hrp = optimise(HierarchicalRiskParity(;
                                          opt = HierarchicalOptimiser(; pe = pr,
                                                                      sets = sets,
                                                                      wf = JuMPWeightFinaliser(;
                                                                                               slv = slv,
                                                                                               lcse = LinearConstraintEstimator(;
                                                                                                                                val = ["tech >= 0.15"])))),
                   rd)
sum(res_hrp.w[findall(in(["AAPL", "AMD", "MSFT"]), rd.nx)])

#=
[`ThresholdWeightFinaliser`](@ref) removes each held weight under a least weight, `lt` for a long
position and `st` for a short one, and moves its mass to the other holdings by the rule `wr`. It
needs no solver and no binary variable. We remove each weight under 4% of the inverse volatility
portfolio, and print the smallest weight that it keeps.
=#

res_thr = optimise(InverseVolatility(; pe = pr,
                                     wf = ThresholdWeightFinaliser(; lt = Threshold(0.04))),
                   rd)
minimum(filter(>(0), res_thr.w))

#=
The finaliser of a constraint with a binary variable, such as a cardinality, needs a
mixed-integer solver, and a failed solve gives an [`OptimisationFailure`](@ref) that lets the
fallback of the optimiser run. The
[weight finalisers example](@ref example-weight-finalisers) covers the distances, the failure,
and the rules of the threshold finaliser.
=#

#src ## Findings (authoring dogfooding — stripped from rendered docs)
#src - Shallow guide page: constraints & costs are JuMPOptimiser keywords (wb/bgt/lcse/tn/fees),
#src   one minimal call each, depth deferred to 4_constraints_costs examples. Verified on kaimon
#src   (session f102cae9).
#src - Verified bindings: wb ub=0.10 caps max weight 37%→10%; group FLOOR "tech >= 0.15" forces
#src   tech 0%→15% (a tech CAP never binds on this slice — min-risk AND max-ratio both put ~0%
#src   in AAPL/AMD/MSFT, so I used a floor for a visible effect). Turnover tightening pulls the
#src   solution toward the reference (directional; `val` is NOT literally sum|Δw|, so prose stays
#src   qualitative). Fees solves on a MaximumRatio objective.
#src - Cross-links to 4_constraints_costs/02 (linear/group), 03 (phylogeny/centrality), 04
#src   (turnover/tracking) point at example pages NOT YET AUTHORED — resolve on Documenter
#src   linkcheck once that group lands. → guide/examples cross-link audit.
#src - §5 Custom objectives/constraints: the worked MomentumTilt/MomentumFloor example was
#src   MOVED to examples/4_constraints_costs/09_Custom_Objectives_and_Constraints.jl (a deep
#src   dive: λ sweep, sense/sign, floor sweep, the k idiom, and vector composition). This page
#src   now keeps only a shallow pointer, matching the guide=shallow / examples=deep split.
#src   §6 comparison drops the two momentum columns (res_tilt/res_floor no longer defined here).
