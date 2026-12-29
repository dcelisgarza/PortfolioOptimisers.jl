# PortfolioOptimisers.jl

`PortfolioOptimisers.jl` is a portfolio optimisation (portfolio optimization) library for Julia.
Every component is an immutable estimator you compose, and you swap a prior, a risk measure or a
constraint by passing a different one to the constructor that takes it.

| Category | Badge |
| :--------- | :---- |
| Docs | [![Stable Documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable) [![Development documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://dcelisgarza.github.io/PortfolioOptimisers.jl/dev) |
| CI | [![Test workflow status](https://github.com/dcelisgarza/PortfolioOptimisers.jl/actions/workflows/Test.yml/badge.svg?branch=main)](https://github.com/dcelisgarza/PortfolioOptimisers.jl/actions/workflows/Test.yml?query=branch%3Amain) [![Docs workflow Status](https://github.com/dcelisgarza/PortfolioOptimisers.jl/actions/workflows/Docs.yml/badge.svg?branch=main)](https://github.com/dcelisgarza/PortfolioOptimisers.jl/actions/workflows/Docs.yml?query=branch%3Amain) [![Aqua](https://github.com/dcelisgarza/PortfolioOptimisers.jl/actions/workflows/Aqua.yml/badge.svg)](https://github.com/dcelisgarza/PortfolioOptimisers.jl/actions/workflows/Aqua.yml) |
| Coverage | [![Coverage](https://codecov.io/gh/dcelisgarza/PortfolioOptimisers.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/dcelisgarza/PortfolioOptimisers.jl) |
| Cite | [![DOI](https://zenodo.org/badge/github/1049970801.svg)](https://doi.org/10.5281/zenodo.21381667) |
| Contribute | [![Contributor Covenant](https://img.shields.io/badge/Contributor%20Covenant-2.1-4baaaa.svg)](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/main/CODE_OF_CONDUCT.md) |
| Misc | [![BestieTemplate](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/JuliaBesties/BestieTemplate.jl/main/docs/src/assets/badge.json)](https://juliabesties.github.io/BestieTemplate.jl/stable/) |

<!-- [![Build Status](https://api.cirrus-ci.com/github/dcelisgarza/PortfolioOptimisers.jl.svg)](https://cirrus-ci.com/github/dcelisgarza/PortfolioOptimisers.jl) -->

<!-- [![All Contributors](https://img.shields.io/github/all-contributors/dcelisgarza/PortfolioOptimisers.jl?labelColor=5e1ec7&color=c0ffee&style=flat-square)](#contributors) -->

> [!CAUTION]
> Investing carries real risk, and portfolio optimisation tries to reduce that risk to a level you can accept. The examples use old data and a mix of stocks, some of which I consider meme stocks, to show how the library works. Nothing in this documentation is financial advice. The only advice here is about how to build a portfolio, and most of it is common knowledge in investing and statistics.

## What it does

The library covers the work from a table of prices to the number of shares you buy.

- **Data.** The library turns prices into returns, cleans them, and selects the assets to optimise. An asset can list, delist or stop trading inside your sample. Each step handles the gap, or throws an error that says why it cannot. See the [guide to the point-in-time universe](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/user_guide/08_Point_in_Time_Universe).
- **Moments.** The covariance estimators include the Gerber, Gerber-IQ, Smyth-Broby, distance, mutual-information and exponentially weighted covariances, and the MCD, S, MM and Tyler estimators, which resist outliers. The library can also shrink, denoise and detone a covariance matrix, and it estimates coskewness and cokurtosis. See the [covariance estimation example](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/examples/2_moments_priors/02_Covariance_Estimation).
- **Priors and views.** The priors include empirical, factor and high-order priors. You can add views with four Black-Litterman variants and with entropy pooling, and you can combine several priors with opinion pooling. See the [data and priors guide](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/user_guide/01_Data_and_Priors).
- **Factor models.** A factor model can take the factor returns you give it, or estimate them from the traits of the assets, such as their size, value and industry. You can then limit the factor exposures of a portfolio and split its risk and return by factor. See the [cross-sectional factor model example](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/examples/7_putting_it_together/05_Cross_Sectional_Factor_Model).
- **Uncertainty sets.** An optimisation can assume the worst expected returns, or the worst covariance, inside a box, an ellipsoid or a norm ball around the estimate. See the [uncertainty sets example](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/examples/2_moments_priors/09_Uncertainty_Sets).
- **Risk measures.** The library has over 50 of them. Among them are variance, lower moments, mean absolute deviation, VaR, CVaR, EVaR and RLVaR, ordered weights arrays, drawdowns, worst realisation, range, skewness, kurtosis, tracking and turnover. See the [risk measures guide](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/user_guide/03_Risk_Measures).
- **Optimisers.** They include mean-risk, risk budgeting, near-optimal centering, hierarchical risk parity, hierarchical equal risk contribution, Schur complement and the naive portfolios. A meta-optimiser nests, stacks, resamples or blends other optimisers. See the [optimisers guide](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/user_guide/02_Optimisers).
- **Online portfolio selection.** These rules update the weights after each new price. They include the rules that follow the winners, the rules that bet on reversion, pattern matching, and mixtures of rules. See the [online portfolio selection guide](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/user_guide/10_Online_Portfolio_Selection).
- **Constraints and costs.** The constraints include budgets, groups, factor exposures, cardinality, concentration limits, turnover, tracking, phylogeny and centrality. The costs are fees and market impact, and you can add your own JuMP expressions. See the [constraints and costs guide](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/user_guide/04_Constraints_and_Costs).
- **Validation and tuning.** You can validate a strategy with walk-forward, k-fold and combinatorial cross-validation, tune it with a grid or a randomised search, and join the steps of a fit in a pipeline. See the [validation and tuning guide](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/user_guide/05_Validation_and_Tuning).
- **Online walk-forward.** A walk-forward can fit a strategy once and update it with the rows of each later fold, in place of a new fit for each fold. You can resume a run when new data arrives. See the [online walk-forward guide](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/user_guide/09_Online_Walk_Forward).
- **Shares and reports.** A finite allocation turns the weights into whole shares, fractions of a share or board lots that your cash can buy. The library plots the results and writes a report in Markdown or HTML. See the [post-processing guide](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/user_guide/06_Post_Processing).

If you do not know where to start, [choosing a strategy](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/user_guide/07_Choosing_a_Strategy) asks four questions about your mandate and ends with three strategies to compare. The [capability catalogue](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/capability_catalogue) lists everything the library can do, and a test fails when the package adds a type you can choose that the catalogue does not list.

## Installation

`PortfolioOptimisers.jl` is a registered package. Install it with the package manager:

```julia
julia> using Pkg

julia> Pkg.add(PackageSpec(; name = "PortfolioOptimisers"))
```

## Roadmap

- The [Issues](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/) page tracks bugs, feature requests, plans and work in progress.

- Releases are frequent, and each one holds one change or a few related changes. The [migration guide](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/migration) lists each breaking change and the code to write instead.

- The [contributing guidelines](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/contribute/1-contributing) say how to send a change.

## Citation

If the library helps your work, cite it with the DOI [10.5281/zenodo.21381667](https://doi.org/10.5281/zenodo.21381667). It stands for every version and opens the newest one. To state the version that you used, take the DOI of that version from the same page.

```bibtex
@software{celisgarza_portfoliooptimisers,
  author    = {Celis Garza, Daniel},
  title     = {{PortfolioOptimisers.jl}},
  year      = {2025},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.21381667},
  url       = {https://doi.org/10.5281/zenodo.21381667}
}
```

## Quick-start

The example below loads a year of prices, finds the portfolio of minimum variance, turns its weights into whole shares, and plots the result. The [examples](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/examples/00_Examples) explain each step at more length, and the docstrings on the [API](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/00_API/) pages include short examples.

The example needs these packages:

- `StatsPlots` loads the plotting extension.
- `Clarabel` and `HiGHS` are the solvers.
- `CSV`, `TimeSeries` and `DataFrames` load and hold the price data.
- `PrettyTables` prints the tables.

The data is the S&P 500 sample in [`examples/SP500.csv.gz`](https://github.com/dcelisgarza/PortfolioOptimisers.jl/tree/main/examples), which has the daily adjusted close prices of 20 large-cap stocks. We keep the last 253 rows, about one year, so the example runs fast. The two functions `fmt1` and `fmt2` format the columns of the two tables that the example prints.

```julia
using PortfolioOptimisers, StatsPlots
using Clarabel, HiGHS
using CSV, TimeSeries, DataFrames
using PrettyTables

fmt1 = (v, i, j) -> begin
    if j == 1
        return Date(v)
    else
        return v
    end
end;
fmt2 = (v, i, j) -> begin
    if j ∈ (1, 2, 3)
        return v
    else
        return isa(v, Number) ? "$(round(v*100, digits=3)) %" : v
    end
end

#! The path is relative, so run this from the root of the repository.
prices = TimeArray(CSV.File(joinpath("examples", "SP500.csv.gz")); timestamp = :Date)[(end - 252):end]
pretty_table(prices[(end - 5):end]; formatters = [fmt1])
```

The file is a gzipped CSV with a `Date` column and one column per asset, and any price history in that shape works. To use live data instead, run the block below in place of the `prices` line above. It downloads the prices with `YFinance.jl` and builds a `TimeArray`:

```julia
using YFinance, TimeSeries
function stock_price_to_time_array(x)
    coln = collect(keys(x))[3:end]
    m = hcat([x[k] for k in coln]...)
    return TimeArray(x["timestamp"], m, Symbol.(coln), x["ticker"])
end
assets = sort!(["AAPL", "AMD", "BAC", "BBY", "CVX", "GE", "HD", "JNJ", "JPM", "KO",
                "LLY", "MRK", "MSFT", "PEP", "PFE", "PG", "RRC", "UNH", "WMT", "XOM"])
prices = get_prices.(assets; startdt = "2024-01-01", enddt = "2025-01-01")
prices = stock_price_to_time_array.(prices)
prices = hcat(prices...)
cidx = colnames(prices)[occursin.(r"adj", string.(colnames(prices)))]
prices = prices[cidx]
TimeSeries.rename!(prices, Symbol.(assets))
```

We compute the returns with `prices_to_returns`. `PortfolioOptimisers.jl` builds its optimisation problems with `JuMP`, so it works with any solver that `JuMP` supports, and it ships with none. A `Solver` holds the solver's `Optimizer`, its settings, and the solver statuses that the library accepts as a solution.

```julia
rd = prices_to_returns(prices)

slv = Solver(; name = :clarabel1, solver = Clarabel.Optimizer,
             settings = Dict("verbose" => false, "max_step_fraction" => 0.9),
             check_sol = (; allow_local = true, allow_almost = true))
```

`MeanRisk` and many other optimisers that solve a mathematical program take a `JuMPOptimiser`, which defines the solvers and the constraints that these optimisers share. A `JuMPOptimiser` takes one `Solver`, or a vector of them that it tries in order. The defaults of `MeanRisk` minimise the variance, which gives the Markowitz portfolio of minimum risk. `optimise` solves the problem, and `res.w` gives the weights.

```julia
opt = JuMPOptimiser(; slv = slv);

mr = MeanRisk(; opt = opt)

res = optimise(mr, rd)
```

The weights are fractions of the portfolio, but you buy whole shares with a fixed amount of cash. `DiscreteAllocation` turns the weights into numbers of shares with a mixed-integer program, so it needs a solver that handles one, here `HiGHS`. It takes the `Solver` directly, without a `JuMPOptimiser`. It needs the optimal weights `res.w`, the latest prices and the cash, which we set to `4206.90`. The table puts the shares, their cost, the optimal weights and the weights of the shares side by side, and the plot shows the compounded cumulative returns of the portfolio of whole shares.

```julia
mip_slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                 settings = Dict("log_to_console" => false),
                 check_sol = (; allow_local = true, allow_almost = true));

da = DiscreteAllocation(; slv = mip_slv)

mip_res = optimise(da, FiniteAllocationInput(; w = res.w, prices = vec(values(prices[end])), cash = 4206.90))

df = DataFrame(:assets => rd.nx, :shares => mip_res.shares, :cost => mip_res.cost,
               :opt_weights => res.w, :mip_weights => mip_res.w)
pretty_table(df; formatters = [fmt2])

plot_portfolio_cumulative_returns(mip_res.w, rd.X; ts = rd.ts, compound = true)
```

![Fig. 1](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/main/docs/src/assets/readme_1.svg)

The plot of each asset's risk contribution needs a risk measure with its statistics set, here the covariance matrix of a `Variance`. `factory` builds a copy of the measure that takes its covariance from the prior result `res.pr`. You can also set it by hand, but `factory` is the better choice in code that builds many measures.

The risk measure needs this step because the library keeps the risk measures apart from the optimisers and their results. The same design lets you put several risk measures in one objective, or use a risk measure as a limit in an optimisation. The [examples](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/examples/00_Examples) show both.

```julia
plot_risk_contribution(factory(Variance(), res.pr), mip_res.w, rd.X; nx = rd.nx, erc = false)
```

![Fig. 2](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/main/docs/src/assets/readme_2.svg)

The histogram shows the distribution of the portfolio returns.

```julia
plot_histogram(mip_res.w, rd.X)
```

![Fig. 3](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/main/docs/src/assets/readme_3.svg)

The drawdown plot shows the compounded drawdowns. Pass `compound = false` for the uncompounded ones.

```julia
plot_drawdowns(mip_res.w, rd.X; ts = rd.ts, compound = true)
```

![Fig. 4](https://github.com/dcelisgarza/PortfolioOptimisers.jl/blob/main/docs/src/assets/readme_4.svg)
