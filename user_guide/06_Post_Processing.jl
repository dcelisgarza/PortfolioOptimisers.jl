#=
```@meta
Description = "Turn the continuous weights of a PortfolioOptimisers.jl portfolio into whole shares under a cash budget, and plot the weights."
```

# [Post-processing](@id user-guide-post-processing)

An optimiser returns continuous weights, which are fractions of the capital. To trade them, you
need whole shares, and to show them to others, you need a report. Post-processing does both. It
turns the weights into whole numbers of shares under a cash budget, and it plots the result. For
more, see the [post-processing examples](@ref example-finite-allocation).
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

res = optimise(MeanRisk(; obj = MinimumRisk(), opt = JuMPOptimiser(; pe = pr, slv = slv)))

#=
## 1. Finite allocation

Finite allocation turns the weights into whole numbers of shares that you can buy with a cash
budget at the last prices. [`GreedyAllocation`](@ref) needs no solver. It goes through the assets
from the largest target weight down, and buys as many whole shares as the target weight pays for.
It then spends the cash that is left on single shares of the assets furthest below their target.
=#

prices = vec(values(X)[end, :])
cash = 100_000.0
alloc = optimise(GreedyAllocation(),
                 FiniteAllocationInput(; w = res.w, prices = prices, cash = cash))

#=
The result holds the whole shares in `shares`, the cost of each asset in `cost`, the weights after
the rounding in `w`, and the cash that is left in `cash`. In the table, the realised weights are
close to the target weights, and the title shows the cash that is left.
=#

invested = sum(alloc.shares .* prices)
pretty_table(DataFrame("Asset" => rd.nx, "Target weight" => res.w,
                       "Shares" => round.(Int, alloc.shares), "Realised weight" => alloc.w);
             formatters = [resfmt],
             title = "Greedy allocation of \$$(round(Int, cash)), invested \$$(round(Int, invested)), cash left \$$(round(alloc.cash, digits = 2))")

#=
[`DiscreteAllocation`](@ref) solves a mixed-integer program to find an exact allocation, and it
needs a [`Solver`](@ref) that handles integer variables. See the
[finite allocation example](@ref example-finite-allocation).

To allocate only some of the assets, cut the allocator and its input to the same assets with
[`port_opt_view`](@ref PortfolioOptimisers.port_opt_view). The view of the allocator keeps the
lot unit of each asset that remains, and the view of the input keeps its weight, its price and
its fees. The weight of an asset that the view leaves out stays in the cash. We allocate the assets that hold at least 1%.
=#

idx = findall(>=(0.01), res.w)
fai = FiniteAllocationInput(; w = res.w, prices = prices, cash = cash)
sel = optimise(PortfolioOptimisers.port_opt_view(GreedyAllocation(), idx),
               PortfolioOptimisers.port_opt_view(fai, idx))
(assets = length(idx), cash_left = sel.cash)

#=
An asset with no price on the date of the allocation has the price `NaN`, and no allocator buys
it. The `wr` keyword of [`FiniteAllocationInput`](@ref) states what its target weight becomes.
`nothing`, the default, leaves its money in the cash. A rule of
[`AbstractWeightRedistributionAlgorithm`](@ref PortfolioOptimisers.AbstractWeightRedistributionAlgorithm),
such as [`ProportionalRedistribution`](@ref), moves it to the other assets of its side. We remove the price of JNJ and move its weight in
proportion, so almost no cash is left.
=#

prices_nan = copy(prices)
prices_nan[findfirst(==("JNJ"), rd.nx)] = NaN
alloc_nan = optimise(GreedyAllocation(),
                     FiniteAllocationInput(; w = res.w, prices = prices_nan, cash = cash,
                                           wr = ProportionalRedistribution()))
alloc_nan.cash

#=
A [`portfolio_report`](@ref) of a prediction with a finite allocation shows the shares, the price
paid for one share, the cost and the realised weight of each asset. See the
[portfolio report example](@ref example-portfolio-report).

## 2. Reporting

[`plot_stacked_bar_composition`](@ref) plots the weights, [`plot_measures`](@ref) plots the risk
against the return of a set of portfolios, [`plot_risk_contribution`](@ref) plots the risk that
each asset contributes, and [`plot_prior`](@ref) plots the moments of the prior. We plot the
weights of the minimum-risk portfolio.
=#

plot_stacked_bar_composition([res], rd; xticks = (1:1, ["Min risk"]))

#src ## Findings (authoring dogfooding — stripped from rendered docs)
#src - Shallow guide page: GreedyAllocation (solver-free) as the blessed finite-allocation path,
#src   DiscreteAllocation (MIP) as the exact alternative. Verified on kaimon (f102cae9):
#src   100k budget → $99,986 invested, $14.22 leftover, realised weights within 0.06% of target.
#src - optimise(GreedyAllocation(), FiniteAllocationInput(; w, prices, cash)) — prices = vec(values(X)[end,:]) (latest row).
#src   Result fields: shares / cost / w (realised) / cash (leftover).
#src - Reporting section points to the plot_* family; 6_post_processing/02_Plotting_and_Reporting
#src   example NOT YET AUTHORED — cross-link resolves once that group lands.
