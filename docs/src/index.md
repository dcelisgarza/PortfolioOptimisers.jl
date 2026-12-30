```@raw html
---
# https://vitepress.dev/reference/default-theme-home-page
layout: home

hero:
  name: "PortfolioOptimisers.jl"
  text: Quantitative portfolio construction
  tagline: Democratising, demystifying, and derisking investing
  image:
    # Root-relative: DocumenterLandingPage remaps a bare filename under `/` into the site's
    # `assets/` directory.
    src: /logo.svg
    alt: PortfolioOptimisers
  actions:
    - theme: brand
      text: Get started
      link: user_guide/00_User_Guide
    - theme: alt
      text: Examples
      link: examples/00_Examples
    - theme: alt
      text: API
      link: 00_API

features:
  - icon: 📅
    title: Point-in-time universe
    details: Assets can list, delist or stop trading inside your sample. Each step handles the gap, or throws an error that says why it cannot.
    link: user_guide/08_Point_in_Time_Universe
    linkText: The point-in-time universe
  - icon: 🧮
    title: Moment estimation
    details: Gerber, Smyth-Broby, mutual-information and regime-adjusted covariances, the robust MCD, S, MM and Tyler estimators, denoising, detoning, coskewness, and cokurtosis.
    link: examples/2_moments_priors/02_Covariance_Estimation
    linkText: Covariance estimation
  - icon: 🔮
    title: Priors and views
    details: Empirical, factor, cross-sectional factor, and high-order priors. Add views with the Black-Litterman family, entropy pooling, or opinion pooling. You can swap the prior and keep the optimiser.
    link: user_guide/01_Data_and_Priors
    linkText: Data and priors
  - icon: 📉
    title: Over 50 risk measures
    details: Variance, semi-moments, mean absolute deviation, VaR, CVaR, EVaR, RLVaR, drawdowns, ordered weights arrays, and tail ranges. Combine several in one objective, or use one as a limit.
    link: user_guide/03_Risk_Measures
    linkText: Risk measures
  - icon: ⚖️
    title: Optimisers and meta-optimisers
    details: Mean-risk, risk budgeting, near-optimal centering, hierarchical risk parity, HERC, Schur complement, naive, with worst-case uncertainty sets. The meta-optimisers nest, stack, resample, and blend them.
    link: user_guide/02_Optimisers
    linkText: Optimisers
  - icon: 📈
    title: Online portfolio selection
    details: Rules that update the weights after each new price. They follow the winners, bet on reversion, match patterns or mix other rules. Measure their regret against the best portfolio in hindsight.
    link: user_guide/10_Online_Portfolio_Selection
    linkText: Online portfolio selection
  - icon: 🔗
    title: Constraints and costs
    details: Budget, group, factor exposure, cardinality, concentration, turnover, tracking, phylogeny, and centrality constraints, plus fees and market impact. Add your own JuMP expressions.
    link: user_guide/04_Constraints_and_Costs
    linkText: Constraints and costs
  - icon: 🔁
    title: Validation and tuning
    details: Walk-forward, k-fold, and combinatorial cross-validation, online walk-forward, grid and randomised hyperparameter search, pipelines, and time-dependent constraints.
    link: user_guide/05_Validation_and_Tuning
    linkText: Validation and tuning
  - icon: 📋
    title: Shares and reports
    details: Turn the weights into whole shares, fractions of a share, or board lots that your cash can buy, plot the results, and write a report in Markdown or HTML.
    link: user_guide/06_Post_Processing
    linkText: Post-processing
---
```

```@meta
CurrentModule = PortfolioOptimisers
Description = "PortfolioOptimisers.jl is a portfolio optimisation (portfolio optimization) library for Julia, built from composable immutable estimators."
```

# PortfolioOptimisers.jl

`PortfolioOptimisers.jl` is a portfolio optimisation (portfolio optimization) library for Julia.
Every component is an immutable estimator you compose, and you swap a prior, a risk measure or a
constraint by passing a different one to the constructor that takes it.

!!! danger

    Investing carries real risk, and portfolio optimisation tries to reduce that risk to a level you can accept. The examples use old data and a mix of stocks, some of which I consider meme stocks, to show how the library works. Nothing in this documentation is financial advice. The only advice here is about how to build a portfolio, and most of it is common knowledge in investing and statistics.

## Before you start

- `PortfolioOptimisers.jl` is in active development, and its version is still `v0.*.*`. A `v0.X.0` release can break your code, and a `v0.X.Y` release does not. The [migration guide](@ref migration) lists each breaking change and the code to write instead.
- The documentation is not complete.
- The tests run almost every line of the library, but not every combination of its components. Check the result of an unusual combination before you use it.
- Open an issue or a discussion for a bug, or for a missing doc, example, feature or test. The [contributing guidelines](@ref contributing) say how to send a change.

## What it does

The library covers the work from a table of prices to the number of shares you buy.

- **Data.** The library turns prices into returns, cleans them, and selects the assets to optimise. An asset can list, delist or stop trading inside your sample. Each step handles the gap, or throws an error that says why it cannot. See [the point-in-time universe](@ref user-guide-the-point-in-time-universe).
- **Moments.** The covariance estimators include the Gerber, Gerber-IQ, Smyth-Broby, distance, mutual-information and exponentially weighted covariances. The [MCD, S, MM and Tyler estimators](@ref example-robust-covariance-estimation) resist outliers. The library can also shrink, denoise and detone a covariance matrix, and it estimates coskewness and cokurtosis. See [covariance estimation](@ref example-covariance-estimation).
- **Priors and views.** The priors include empirical, factor and high-order priors. You can add views with four Black-Litterman variants and with entropy pooling, and you can combine several priors with opinion pooling. See [data and priors](@ref user-guide-data-and-priors).
- **Factor models.** A factor model can take the factor returns you give it, or estimate them from the traits of the assets, such as their size, value and industry. You can then limit the factor exposures of a portfolio and split its risk and return by factor. See [the cross-sectional factor model](@ref example-cross-sectional-factor-model-end-to-end).
- **Uncertainty sets.** An optimisation can assume the worst expected returns, or the worst covariance, inside a box, an ellipsoid or a norm ball around the estimate. See [uncertainty sets](@ref example-uncertainty-sets).
- **Risk measures.** The library has over 50 of them. Among them are variance, lower moments, mean absolute deviation, VaR, CVaR, EVaR and RLVaR, ordered weights arrays, drawdowns, worst realisation, range, skewness, kurtosis, tracking and turnover. See [risk measures](@ref user-guide-risk-measures).
- **Optimisers.** They include mean-risk, risk budgeting, near-optimal centering, hierarchical risk parity, hierarchical equal risk contribution, Schur complement and the naive portfolios. A meta-optimiser nests, stacks, resamples or blends other optimisers. See [optimisers](@ref user-guide-optimisers).
- **Online portfolio selection.** These rules update the weights after each new price. They include the rules that follow the winners, the rules that bet on reversion, pattern matching, and mixtures of rules. See [online portfolio selection](@ref user-guide-online-portfolio-selection).
- **Constraints and costs.** The constraints include budgets, groups, factor exposures, cardinality, concentration limits, turnover, tracking, phylogeny and centrality. The costs are fees and market impact, and you can add your own JuMP expressions. See [constraints and costs](@ref user-guide-constraints-and-costs).
- **Validation and tuning.** You can validate a strategy with walk-forward, k-fold and combinatorial cross-validation, tune it with a grid or a randomised search, and join the steps of a fit in a pipeline. See [validation and tuning](@ref user-guide-validation-and-tuning).
- **Online walk-forward.** A walk-forward can fit a strategy once and update it with the rows of each later fold, in place of a new fit for each fold. You can resume a run when new data arrives. See [the online walk-forward](@ref user-guide-the-online-walk-forward).
- **Shares and reports.** A finite allocation turns the weights into whole shares, fractions of a share or board lots that your cash can buy. The library plots the results and writes a report in Markdown or HTML. See [post-processing](@ref user-guide-post-processing).

If you do not know where to start, [choosing a strategy](@ref user-guide-choosing-a-strategy) asks four questions about your mandate and ends with three strategies to compare. The [capability catalogue](@ref capability-catalogue) lists everything the library can do, and a test fails when the package adds a type you can choose that the catalogue does not list.

## Installation

`PortfolioOptimisers.jl` is a registered package. Install it with the package manager:

```julia
julia> using Pkg

julia> Pkg.add(PackageSpec(; name = "PortfolioOptimisers"))
```

## Roadmap

- The [Issues](https://github.com/dcelisgarza/PortfolioOptimisers.jl/issues/) page tracks bugs, feature requests, plans and work in progress.

- Releases are frequent, and each one holds one change or a few related changes. The [migration guide](@ref migration) lists each breaking change and the code to write instead.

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

This section loads a year of prices, finds the portfolio of minimum variance, turns its weights into whole shares, and plots the result. The [examples](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/examples/00_Examples) explain each step at more length, and the docstrings on the [API](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/00_API) pages include short examples.

We first load the packages that the example needs.

- `StatsPlots` loads the plotting extension.
- `Clarabel` and `HiGHS` are the solvers.
- `CSV`, `TimeSeries` and `DataFrames` load and hold the price data.
- `PrettyTables` prints the tables.

The two functions `fmt1` and `fmt2` format the columns of the two tables that the example prints.

```@example 0_index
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
end;
nothing # hide
```

The data is the S&P 500 sample that ships with the documentation. It has the daily adjusted close prices of 20 large-cap stocks, and we keep the last 253 rows, about one year, so the example runs fast.

```@example 0_index
prices = TimeArray(CSV.File(joinpath(@__DIR__, "examples", "SP500.csv.gz"));
                   timestamp = :Date)[(end - 252):end]
pretty_table(prices[(end - 5):end]; formatters = [fmt1])
```

!!! tip "Using your own data"
    The file above is a gzipped CSV with a `Date` column and one column per asset, and any price history in that shape works. To use live data, download it with `YFinance.jl` and build a `TimeArray`:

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

We compute the returns with [`prices_to_returns`](@ref).

```@example 0_index
rd = prices_to_returns(prices)
```

`PortfolioOptimisers.jl` builds its optimisation problems with `JuMP`, so it works with any solver that `JuMP` supports, and it ships with none. A [`Solver`](@ref) holds the solver's `Optimizer`, its settings, and the solver statuses that the library accepts as a solution.

```@example 0_index
slv = Solver(; name = :clarabel1, solver = Clarabel.Optimizer,
             settings = Dict("verbose" => false, "max_step_fraction" => 0.9),
             check_sol = (; allow_local = true, allow_almost = true))
```

`MeanRisk` and many other optimisers that solve a mathematical program take a [`JuMPOptimiser`](@ref), which defines the solvers and the constraints that these optimisers share. A `JuMPOptimiser` takes one [`Solver`](@ref), or a vector of them that it tries in order. [`DiscreteAllocation`](@ref), which we use below, takes a `Solver` directly.

```@example 0_index
opt = JuMPOptimiser(; slv = slv);
nothing # hide
```

We use [`MeanRisk`](@ref). Its defaults minimise the variance, which gives the Markowitz portfolio of minimum risk.

```@example 0_index
mr = MeanRisk(; opt = opt)
```

The printout shows the settings of the estimator and of its `JuMPOptimiser`. Most of them are constraints, and the [examples](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/examples/00_Examples) show how to set them.

We solve the problem with [`optimise`](@ref).

```@example 0_index
res = optimise(mr, rd)
```

`res.sol` holds the solution, and `res.w` gives the weights.

The weights are fractions of the portfolio, but you buy whole shares with a fixed amount of cash. A finite allocation turns the weights into numbers of shares. [`GreedyAllocation`](@ref) is fast and always finishes, but its answer is not always the best one. [`DiscreteAllocation`](@ref) solves a mixed-integer program, so it needs a solver that handles one.

We use `DiscreteAllocation`, with `HiGHS` as the mixed-integer solver.

```@example 0_index
mip_slv = Solver(; name = :highs1, solver = HiGHS.Optimizer,
                 settings = Dict("log_to_console" => false),
                 check_sol = (; allow_local = true, allow_almost = true))

da = DiscreteAllocation(; slv = mip_slv)
```

The discrete allocation minimises the distance between the ideal allocation and the one you can afford, plus the leftover cash. Its `wf` keyword picks the distance, which is the L1 or the L2 norm of the absolute or the relative difference. It needs three inputs, which `FiniteAllocationInput` holds: the optimal weights `res.w`, the latest prices `vec(values(prices[end]))`, and the cash, which we set to `4206.90`.

```@example 0_index
mip_res = optimise(da, FiniteAllocationInput(; w = res.w, prices = vec(values(prices[end])), cash = 4206.90))
```

We put the shares, their cost, the optimal weights and the weights of the shares in one table, to compare the two sets of weights.

```@example 0_index
df = DataFrame(:assets => rd.nx, :shares => mip_res.shares, :cost => mip_res.cost,
               :opt_weights => res.w, :mip_weights => mip_res.w)
pretty_table(df; formatters = [fmt2])
```

We plot the compounded cumulative returns of the portfolio of whole shares.

```@example 0_index
plot_portfolio_cumulative_returns(mip_res.w, rd.X; ts = rd.ts, compound = true)
```

The plot of each asset's risk contribution needs a risk measure with its statistics set, here the covariance matrix of a `Variance`. [`factory`](@ref) builds a copy of the measure that takes its covariance from the prior result `res.pr`. You can also set it by hand, but `factory` is the better choice in code that builds many measures.

The risk measure needs this step because the library keeps the risk measures apart from the optimisers and their results. The same design lets you put several risk measures in one objective, or use a risk measure as a limit in an optimisation. The [examples](https://dcelisgarza.github.io/PortfolioOptimisers.jl/stable/examples/00_Examples) show both.

```@example 0_index
plot_risk_contribution(factory(Variance(), res.pr), mip_res.w, rd.X; nx = rd.nx)
```

The histogram shows the distribution of the portfolio returns.

```@example 0_index
plot_histogram(mip_res.w, rd.X)
```

The drawdown plot shows the compounded drawdowns. Pass `compound = false` for the uncompounded ones.

```@example 0_index
plot_drawdowns(mip_res.w, rd.X; ts = rd.ts, compound = true)
```

The [Plotting](@ref api-plotting) page lists the other plots.
