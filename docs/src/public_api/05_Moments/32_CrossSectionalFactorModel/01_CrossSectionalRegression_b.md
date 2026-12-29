```@meta
Description = "Cross-Sectional Regression (b), public API of PortfolioOptimisers.jl: StatsAPI.predict, AbstractLeverageOneMask, MaskedLeverageOne, UnmaskedLeverageOne, …"
```

# Cross-Sectional Regression (b)

## Functions

```@docs
StatsAPI.predict(csr::CrossSectionalRegression, Z::Arr3Num)
```

## The leverage-one rule

The fit reproduces the return of an asset that is the only member of its level at an observation, so the residual of the asset is zero. The leverage-one rule says how a reader takes that residual. [`MaskedLeverageOne`](@ref) reads it as a gap, and [`UnmaskedLeverageOne`](@ref) reads it as it stands. A [`CrossSectionalFactorPrior`](@ref) has two fields with a rule: `leverage_one_mask` for the residuals that it scales into its scenarios, and `variance_leverage_one_mask` for the idiosyncratic variance that it reports.

```@docs
AbstractLeverageOneMask
MaskedLeverageOne
UnmaskedLeverageOne
PortfolioOptimisers.leverage_one_residuals
PortfolioOptimisers.leverage_one_variance_marks
```
