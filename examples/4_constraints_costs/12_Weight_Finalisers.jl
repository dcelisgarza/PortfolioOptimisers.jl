#=
```@meta
Description = "Weight finalisers in PortfolioOptimisers.jl: constraints on clustering and naive optimisers, and a least position size with no binary variable."
```

# [Weight finalisers](@id example-weight-finalisers)

A clustering optimiser, such as [`HierarchicalRiskParity`](@ref), and a naive optimiser, such as
[`InverseVolatility`](@ref), solve no programme. They compute their weights by a formula, and a
weight finaliser then moves the weights into their bounds. The `wf` keyword of the optimiser
holds the finaliser. This page shows the two finalisers that do more than repair the bounds.

 1. [`JuMPWeightFinaliser`](@ref) solves a JuMP programme after the formula. It takes every
    constraint keyword of a [`JuMPOptimiser`](@ref), such as a group constraint, a turnover
    limit or a cardinality, so the formula of the optimiser meets constraints that it cannot
    state itself.
 2. [`ThresholdWeightFinaliser`](@ref) removes each held weight under a least weight, and moves
    its mass to the other holdings. It needs no solver and no binary variable.

!!! tip "When to reach for this"
    Reach for a [`JuMPWeightFinaliser`](@ref) when you want the weights of a clustering or a
    naive optimiser under a constraint of a mandate, and you accept one more solve. Reach for a
    [`ThresholdWeightFinaliser`](@ref) when you want a least position size and no mixed-integer
    solver. When you can state the whole problem as a programme, a [`JuMPOptimiser`](@ref) with the
    same constraints optimises the objective under them, where a finaliser only moves the weights
    of the formula to the nearest weights that meet them.
=#

using PortfolioOptimisers, CSV, TimeSeries, DataFrames, PrettyTables, Clarabel, HiGHS

resfmt = (v, i, j) -> begin
    return if j == 1
        v
    else
        isa(v, AbstractFloat) ? "$(round(v*100, digits=3)) %" : v
    end
end;

#=
## 1. Setup

We load one year of prices and fit an empirical prior. Clarabel solves the continuous
programmes, and HiGHS solves the mixed-integer programmes. The base portfolio is the hierarchical
risk parity portfolio with the default finaliser, which only repairs the bounds.
=#

X = TimeArray(CSV.File(joinpath(@__DIR__, "..", "SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
rd = prices_to_returns(X)
pr = prior(EmpiricalPrior(), rd)

slv = Solver(; name = :clarabel, solver = Clarabel.Optimizer,
             settings = Dict("verbose" => false),
             check_sol = (; allow_local = true, allow_almost = true))
mip_slv = Solver(; name = :highs, solver = HiGHS.Optimizer,
                 settings = Dict("log_to_console" => false))

function hrp(; kwargs...)
    return HierarchicalRiskParity(; opt = HierarchicalOptimiser(; pe = pr, kwargs...))
end
res_base = optimise(hrp(), rd)

#=
## 2. A constraint on a clustering optimiser

Each constraint keyword of a [`JuMPOptimiser`](@ref) is a keyword of
[`JuMPWeightFinaliser`](@ref) too, and the finaliser holds it in a [`ConstraintBlock`](@ref). The
finaliser solves for the weights that meet every constraint of its block and lie nearest to the
weights of the formula. The optimiser keeps two things: the weight bounds `wb` and the
[`UniverseSets`](@ref) `sets`. A constraint that names assets resolves against the sets of the
optimiser.

We require the tech group to hold at least 15% of the weight, as the
[constraints and costs guide](@ref user-guide-constraints-and-costs) does for a minimum-risk
portfolio. The base portfolio holds less than 7% in the group.
=#

sets = UniverseSets(; dict = Dict("nx" => rd.nx, "tech" => ["AAPL", "AMD", "MSFT"]))
tech = findall(in(["AAPL", "AMD", "MSFT"]), rd.nx)
lcse = LinearConstraintEstimator(; val = ["tech >= 0.15"])

res_grp = optimise(hrp(; sets = sets, wf = JuMPWeightFinaliser(; slv = slv, lcse = lcse)),
                   rd)

println("Tech weight of the base portfolio: ", round(sum(res_base.w[tech]); digits = 4))
println("Tech weight with the group floor:  ", round(sum(res_grp.w[tech]); digits = 4))
@assert sum(res_grp.w[tech]) >= 0.15 - 1e-6

#=
A turnover limit works the same way. [`Turnover`](@ref) bounds the change of the weight of each
asset from a reference portfolio. We use the equal-weighted portfolio as the portfolio that you
hold, and we bound the change of each weight at 0.02. The cell prints the largest change.
=#

w_held = fill(inv(length(rd.nx)), length(rd.nx))
res_tn = optimise(hrp(;
                      wf = JuMPWeightFinaliser(; slv = slv,
                                               tn = Turnover(; w = w_held, val = 0.02))),
                  rd)

println("Largest change from the held portfolio: ",
        round(maximum(abs.(res_tn.w .- w_held)); digits = 4))
@assert maximum(abs.(res_tn.w .- w_held)) <= 0.02 + 1e-6

#=
## 3. A mixed-integer constraint on a naive optimiser

A naive optimiser takes the finaliser through the same `wf` keyword. A cardinality `card`
adds a binary variable for each asset, so the programme of the finaliser is a mixed-integer
programme, and its `slv` must solve one. We cap the inverse volatility portfolio at eight assets.
The default distance of the finaliser is a 1-norm, so the programme is linear and HiGHS solves it.
=#

res_iv = optimise(InverseVolatility(; pe = pr,
                                    wf = JuMPWeightFinaliser(; slv = mip_slv, card = 8)),
                  rd)

println("Assets held by the capped inverse volatility portfolio: ",
        count(>(1e-8), res_iv.w))
@assert count(>(1e-8), res_iv.w) <= 8

#=
## 4. The distance that the finaliser minimises

The `norm` keyword of the finaliser states the distance between the weights of the formula and
the finalised weights. The default [`ErrorWeightFinaliser`](@ref) is the 1-norm of the relative
deviation, and it moves as few weights as it can. A projection geometry measures the distance as
a divergence: [`EuclideanProjection`](@ref) is the squared Euclidean distance, and
[`EntropicProjection`](@ref) is the relative entropy.

We finalise the base portfolio under the group floor of section 2 with each of the three. The
table prints the ratio of each finalised weight to the base weight.
=#

algs = [ErrorWeightFinaliser(), EuclideanProjection(), EntropicProjection()]
alg_labels = ["1-norm", "Euclidean", "Entropic"]
res_algs = [optimise(hrp(; sets = sets,
                         wf = JuMPWeightFinaliser(; slv = slv, lcse = lcse, obj = alg)),
                     rd) for alg in algs]

pretty_table(DataFrame(["Asset" => rd.nx,
                        [alg_labels[i] => res_algs[i].w ./ res_base.w
                         for i in eachindex(algs)]...]);
             title = "Ratio of the finalised weight to the base weight")

#=
The 1-norm moves the whole deficit of the group from one asset to another, and it leaves every
other weight as it was. The Euclidean distance spreads the change over every asset. The entropic
divergence scales the weights of the tech group by one factor, and every other weight by another,
so it keeps the ratios of the weights inside each part of the book. The cell prints the spread of
the ratios outside the group.
=#

ratios = (res_algs[3].w ./ res_base.w)[setdiff(eachindex(rd.nx), tech)]
println("Spread of the entropic ratios outside the tech group: ",
        round(maximum(ratios) - minimum(ratios); sigdigits = 2))
@assert maximum(ratios) - minimum(ratios) < 1e-3

#=
## 5. A failed solve

A finaliser whose solver cannot solve its programme repairs the bounds alone, with an
[`IterativeWeightFinaliser`](@ref), and logs a warning. When the block holds a constraint, that
repair can break it, so the result carries an [`OptimisationFailure`](@ref). Its `res` holds the
record of each solver that the finaliser tried, by the name of the solver.

Clarabel solves no programme with a binary variable, so we give it the cardinality of section 3.
=#

res_fail = optimise(hrp(; wf = JuMPWeightFinaliser(; slv = slv, card = 8)), rd)
println("Return code: ", nameof(typeof(res_fail.retcode)))
println("Solver trials: ", join(keys(res_fail.retcode.res), ", "))
@assert isa(res_fail.retcode, OptimisationFailure)

#=
A failure lets the fallback of the optimiser run. We give the optimiser a fallback `fb` that holds
the same cardinality on HiGHS, so the result meets the cardinality, and the `fb` field of the result
records the failed attempt.
=#

res_fb = optimise(HierarchicalRiskParity(;
                                         opt = HierarchicalOptimiser(; pe = pr,
                                                                     wf = JuMPWeightFinaliser(;
                                                                                              slv = slv,
                                                                                              card = 8)),
                                         fb = hrp(;
                                                  wf = JuMPWeightFinaliser(; slv = mip_slv,
                                                                           card = 8))), rd)
println("Return code with the fallback: ", nameof(typeof(res_fb.retcode)))
println("Assets held: ", count(>(1e-8), res_fb.w))
@assert isa(res_fb.retcode, OptimisationSuccess) && count(>(1e-8), res_fb.w) <= 8

#=
## 6. A least position size with no binary variable

[`ThresholdWeightFinaliser`](@ref) removes each held weight under a least weight, `lt` for a long
position and `st` for a short one. It removes the smallest weight first, and moves its mass to the
other held weights of its side by the rule `wr`. The default rule,
[`ProportionalRedistribution`](@ref), moves the mass in proportion to the weights.
[`EvenRedistribution`](@ref) moves it in equal parts.

A [`JuMPWeightFinaliser`](@ref) with the same `lt` solves a mixed-integer programme over the same
set of weights, and finds the weights nearest to the base portfolio. We set a least weight of 4%
on the base portfolio with the three finalisers. The table prints the weights, and the cell
prints the total change from the base weights.
=#

thr = Threshold(0.04)
res_prop = optimise(hrp(; wf = ThresholdWeightFinaliser(; lt = thr)), rd)
res_even = optimise(hrp(;
                        wf = ThresholdWeightFinaliser(; lt = thr,
                                                      wr = EvenRedistribution())), rd)
res_mip = optimise(hrp(; wf = JuMPWeightFinaliser(; slv = mip_slv, lt = thr)), rd)

thr_res = [res_base, res_prop, res_even, res_mip]
thr_labels = ["Base", "Proportional", "Even", "Mixed-integer"]
pretty_table(DataFrame(["Asset" => rd.nx,
                        [thr_labels[i] => thr_res[i].w for i in eachindex(thr_res)]...]);
             formatters = [resfmt], title = "Weights under a least weight of 4%")

for i in 2:4
    println(thr_labels[i], ": total change ",
            round(sum(abs, thr_res[i].w .- res_base.w); digits = 4), ", assets held ",
            count(>(1e-8), thr_res[i].w))
end
@assert all(r -> all(x -> x < 1e-8 || x >= 0.04 - 1e-6, r.w), thr_res[2:4])

#=
Each finaliser holds no weight under 4%. The proportional rule raises the weights that it keeps
after each removal, so a weight that starts under 4%, such as the weight of GE, can rise over the
threshold before its turn comes, and stay. The mixed-integer programme lifts several small weights
to 4% in place of removing them, so it moves the weights least.

## 7. The finaliser against the mixed-integer threshold

A [`JuMPOptimiser`](@ref) states `lt` as a constraint of its own programme, so it optimises the
objective under the threshold, as the
[cardinality and threshold example](@ref example-cardinality-and-threshold) shows. A
[`Blend`](@ref) of one optimiser runs a finaliser on the weights of that optimiser after the solve,
and needs no binary variable.

We minimise the conditional value at risk, whose programme is linear, so HiGHS solves the
mixed-integer form. The cell prints the risk of the two portfolios under a least weight of 10%.
=#

mr = MeanRisk(; r = ConditionalValueatRisk(), obj = MinimumRisk(),
              opt = JuMPOptimiser(; pe = pr, slv = mip_slv))
res_cvar_mip = optimise(MeanRisk(; r = ConditionalValueatRisk(), obj = MinimumRisk(),
                                 opt = JuMPOptimiser(; pe = pr, slv = mip_slv,
                                                     lt = Threshold(0.1))))
res_cvar_fin = optimise(Blend(; members = [mr],
                              wf = ThresholdWeightFinaliser(; lt = Threshold(0.1))), rd)

cvar(w) = expected_risk(ConditionalValueatRisk(), w, pr.X)
pretty_table(DataFrame("Asset" => rd.nx, "Mixed-integer" => res_cvar_mip.w,
                       "Finaliser" => res_cvar_fin.w); formatters = [resfmt],
             title = "Minimum CVaR weights under a least weight of 10%")
println("CVaR of the mixed-integer portfolio: ", round(cvar(res_cvar_mip.w); digits = 6))
println("CVaR of the finalised portfolio:     ", round(cvar(res_cvar_fin.w); digits = 6))
@assert cvar(res_cvar_mip.w) <= cvar(res_cvar_fin.w) + 1e-8

#=
The mixed-integer programme keeps one asset at the threshold, and its risk is the lower of the
two. The finaliser removes that asset after the solve, and pays a higher risk, but it solves no
mixed-integer programme.

## 8. Mass to cash, the retry rule and the net mass

With `wr = nothing` the finaliser moves each mass that it removes to cash, so the weights sum to
less than the budget. The finaliser logs a warning that gives the mass, and under `strict = true`
the optimiser raises an error in its place.
=#

res_cash = optimise(hrp(; wf = ThresholdWeightFinaliser(; lt = thr, wr = nothing)), rd)
println("Sum of the weights with wr = nothing: ", round(sum(res_cash.w); digits = 4))
@assert sum(res_cash.w) < 1

#=
Two more fields decide what the finaliser does when a side of a long-short book loses its last
holding, or must lift a short weight to its threshold. We call
[`opt_weight_bounds`](@ref) on two small books, so the weights are easy to read.

The field `retry` states what the finaliser does when the last held weight of a side is under
its threshold. That weight goes to the nearer of zero and its threshold. Under the default
[`FailureRetry`](@ref), the finaliser tries the other choice only when the first one fails. A
short side whose rule is `nothing` moves its mass to cash, which is a success, so the result
stands. [`BudgetRetry`](@ref) also tries the other choice when the first one moves a mass to cash,
and keeps the run that keeps the budget. [`LeastCashRetry`](@ref) keeps the run with the least mass
in cash.

The book below holds one short position of 0.0001, under its least weight of 0.068. The long side
moves its mass in proportion, and the short side has no rule.
=#

wls = WeightBounds(; lb = -1.0, ub = 1.0)
w_ls = [0.0968, -0.0001, 0.0084]
function retry_wf(retry)
    return ThresholdWeightFinaliser(; st = Threshold(0.068), retry = retry,
                                    wr = SideRedistribution(;
                                                            l = ProportionalRedistribution()))
end
w_failure = PortfolioOptimisers.opt_weight_bounds(retry_wf(FailureRetry()), wls, w_ls)
w_budget = PortfolioOptimisers.opt_weight_bounds(retry_wf(BudgetRetry()), wls, w_ls)

pretty_table(DataFrame("Asset" => 1:3, "Book" => w_ls, "FailureRetry" => w_failure,
                       "BudgetRetry" => w_budget); formatters = [resfmt],
             title = "A short position under its least weight")
println("Sum: book ", round(sum(w_ls); digits = 4), ", FailureRetry ",
        round(sum(w_failure); digits = 4), ", BudgetRetry ",
        round(sum(w_budget); digits = 4))
@assert sum(w_budget) ≈ sum(w_ls) && !(sum(w_failure) ≈ sum(w_ls))

#=
Under [`FailureRetry`](@ref) the short position goes to zero and its mass to cash. Under
[`BudgetRetry`](@ref) the short position goes to its threshold, the long side funds it, and the
budget stays. The gross exposure of the book grows in exchange.

The field `net` applies to a side whose rule is `nothing`. Under the default `net = true`, the
side sets the mass that it frees against the mass that it needs to lift a weight to its threshold,
and cash takes the difference. Under `net = false`, cash takes each freed mass, and each lift
needs a source of its own. In the book below, the short side frees 0.05 from asset 3 and needs 0.05
to lift asset 4 to its least weight of 0.2.
=#

w_net = [0.8, 0.4, -0.05, -0.15]
net_wf(net) = ThresholdWeightFinaliser(; st = Threshold(0.2), wr = nothing, net = net)
w_net_true = PortfolioOptimisers.opt_weight_bounds(net_wf(true), wls, w_net)
w_net_false = PortfolioOptimisers.opt_weight_bounds(net_wf(false), wls, w_net)

pretty_table(DataFrame("Asset" => 1:4, "Book" => w_net, "net = true" => w_net_true,
                       "net = false" => w_net_false); formatters = [resfmt],
             title = "A short side that frees and needs the same mass")
@assert sum(w_net_true) ≈ sum(w_net)

#=
Under `net = true` the two masses cancel, asset 4 reaches its threshold, and the budget stays.
Under `net = false` the lift has no source, so the first run fails, and the default retry sends
asset 4 to zero. [`CashDeficitSource`](@ref) in the field `d_src` takes such a lift from cash.

## 9. A cap on an asset with no risk

An inverse volatility portfolio gives the whole budget to an asset whose volatility is zero, such as a
cash column. A cap on that asset frees the rest of the budget, and the default finaliser shares it
between the other assets in proportion to their inverse volatilities. We add a cash column to the
returns, and cap each asset at 30%.
=#

rd_cash = ReturnsResult(; nx = [rd.nx; "CASH"], X = [rd.X zeros(size(rd.X, 1))], ts = rd.ts)
pe_cash = EmpiricalPrior(;
                         ce = PortfolioOptimisersCovariance(;
                                                            mp = MatrixProcessing(;
                                                                                  pdm = nothing)))
res_free = optimise(InverseVolatility(; pe = pe_cash), rd_cash)
res_cap = optimise(InverseVolatility(; pe = pe_cash,
                                     wb = WeightBounds(; lb = 0.0, ub = 0.3)), rd_cash)
res_risky = optimise(InverseVolatility(; pe = pr), rd)

pretty_table(DataFrame("Asset" => rd_cash.nx, "No cap" => res_free.w,
                       "Cap of 30%" => res_cap.w, "No cash column" => [res_risky.w; 0.0]);
             formatters = [resfmt], title = "Inverse volatility weights with a cash column")
@assert res_cap.w[1:(end - 1)] ≈ 0.7 * res_risky.w

#=
The capped portfolio holds 30% in cash, and 70% in the inverse volatility portfolio of the assets
with risk.

A [`JuMPWeightFinaliser`](@ref) with a penalty on its objective treats such an asset in one of two
ways. The `placement` of [`ErrorWeightFinaliser`](@ref) chooses, and
`ErrorWeightFinaliser(; placement = LevelZeroPenaltyPlacement())` makes the weights change smoothly with
the size of the penalty.

## What to take away

  - A [`JuMPWeightFinaliser`](@ref) gives a clustering or a naive optimiser every constraint of a
    [`JuMPOptimiser`](@ref). The weights of the formula move to the nearest weights that meet the
    constraints, at the cost of one solve, and a mixed-integer solve for a mixed-integer
    constraint.
  - The `obj` of the finaliser states the distance. The 1-norm changes few weights, and the
    entropic divergence keeps the ratios of the weights inside each part of the book.
  - A failed solve of a finaliser with a constraint gives an [`OptimisationFailure`](@ref), and
    the fallback of the optimiser runs.
  - A [`ThresholdWeightFinaliser`](@ref) holds a least position size with no solver. It moves the
    weights further than the mixed-integer forms, and a [`Blend`](@ref) of one optimiser applies it
    to any optimiser.
=#
