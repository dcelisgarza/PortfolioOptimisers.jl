```@meta
Description = "Prior Scenarios (a), private API of PortfolioOptimisers.jl: RegressionStage, CachedFactorReturns, scenario_fill_pairs, scenario_fill_msg, …"
```

# [Prior Scenarios (a): private API](@id private-api-prior-scenarios)

A prior result carries its scenarios in `X`. A cap on the number of scenarios keeps the last rows of the observations. The scenario fill writes zero into each gap of an investable asset, so that a risk measure that reads the scenarios reads a complete matrix. The functions below find the entries to fill, resolve the limit on the filled share, keep the rows under the cap, cut a nested prior result to the rows that a wrapping prior keeps, put the probabilities of the scenarios on the rows that the moments read, and report the filled entries. The function that fills them is on the page of part (b). A Cross-Sectional Factor Prior reads its scenarios from the factor returns of its regression, so two functions fit that regression and give those rows to an entropy pooling prior around it.
A fit with `cache_reg = true` stores a cache, and six functions store it or read it, so the refit of an entropy pooling prior runs no regression. They store the cache on the block, find the block of the cache, and read its factor returns. They split the return forecast of the block, and run the steps of the assembly that read the factor moments. The last one keeps the cache of a pool in the factor slot.

Five more functions give the return forecast and the scenario weights of a Cross-Sectional Factor Prior. They cut the family basis to the row of a split, split a forecast into the part that the factors explain and an alpha, fit the return forecast of the block, blend the forecast into the factor means, and divide the scenario weights of the factors by their sum. The function that gives the return scenarios of the assets is on the page of part (b). Three more functions count the scenarios of a prior with only the steps that drop rows, and check the rows that the exposure lag leaves. Two functions state the effective count of the moments of an empirical prior, and fit its mean together with the count that the fit states.

## Types

```@docs
PortfolioOptimisers.RegressionStage
PortfolioOptimisers.CachedFactorReturns
```

## Functions

```@docs
scenario_fill_pairs
scenario_fill_msg
resolve_fill_limit
PortfolioOptimisers.scenario_window
PortfolioOptimisers.scenario_tail
PortfolioOptimisers.scenario_weights
PortfolioOptimisers.cross_sectional_regression_stage
PortfolioOptimisers.cross_sectional_factor_scenarios
PortfolioOptimisers.cross_sectional_cached_block
PortfolioOptimisers.cross_sectional_cached_scenarios
PortfolioOptimisers.cross_sectional_forecast_split
PortfolioOptimisers.cross_sectional_split_basis
PortfolioOptimisers.cross_sectional_alpha_split
PortfolioOptimisers.cross_sectional_return_forecast
PortfolioOptimisers.cross_sectional_forecast_mu
PortfolioOptimisers.cross_sectional_scenario_weights
PortfolioOptimisers.cross_sectional_moment_prior
PortfolioOptimisers.cross_sectional_kept_cache
PortfolioOptimisers.cross_sectional_stored_cache
PortfolioOptimisers.kept_scenarios
PortfolioOptimisers.scenario_count
PortfolioOptimisers.scenario_moment_counts
PortfolioOptimisers.mean_with_count
PortfolioOptimisers.scenario_fill_report
PortfolioOptimisers.scenario_fill_remember!
```
