```@meta
Description = "Least angle regression, public API of PortfolioOptimisers.jl: LeastAngleRegression."
```

# Least angle regression

[`LeastAngleRegression`](@ref) solves a [`Lasso`](@ref) exactly. It follows the coefficients from the largest strength down to the strength of the fit, and it is the default algorithm of [`Lasso`](@ref).

```@docs
LeastAngleRegression
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
