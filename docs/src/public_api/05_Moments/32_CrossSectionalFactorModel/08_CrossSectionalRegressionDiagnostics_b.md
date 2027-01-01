```@meta
Description = "Cross-Sectional Regression Diagnostics (b), public API of PortfolioOptimisers.jl: cross_sectional_regression_r2, cross_sectional_regression_adjusted_r2, …"
```

# Cross-Sectional Regression Diagnostics (b)

## Functions

```@docs
cross_sectional_regression_r2(B::Arr3Num, f::MatNum, eps::MatNum, w::Option{<:MatNum} = nothing)
cross_sectional_regression_adjusted_r2
cross_sectional_regression_r2(csr::CrossSectionalRegression, Z::Arr3Num, X::MatNum, W::MatNum)
mean_cross_sectional_regression_r2
```
