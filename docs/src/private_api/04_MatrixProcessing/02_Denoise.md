```@meta
Description = "Denoise, private API of PortfolioOptimisers.jl: find_max_eval, _denoise!, denoised_condition_number!, denoised_extreme_eigenvalues!, condition_alpha_floor."
```

# Denoise: private API

[`denoise!`](@ref) and [`denoise`](@ref) call the functions below. [`find_max_eval`](@ref) estimates the upper edge of the Marčenko-Pastur distribution, which separates the eigenvalues of noise from those of signal. A new denoising algorithm adds a method to `_denoise!`. [`ConditionNumberAlpha`](@ref) reads the condition number of the denoised matrix with `denoised_condition_number!`, and starts its search at the weight of `condition_alpha_floor`. Both read the eigenvalues of the matrix with `denoised_extreme_eigenvalues!`.

```@docs
find_max_eval
_denoise!
PortfolioOptimisers.denoised_condition_number!
PortfolioOptimisers.denoised_extreme_eigenvalues!
PortfolioOptimisers.condition_alpha_floor
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
