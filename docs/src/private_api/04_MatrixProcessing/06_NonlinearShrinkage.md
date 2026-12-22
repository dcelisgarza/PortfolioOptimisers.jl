```@meta
Description = "Nonlinear shrinkage, private API of PortfolioOptimisers.jl: shrinkage_law, law_rows, law_kish, law_sums, law_transform, law_real_root, law_branch_root, …"
```

# Nonlinear shrinkage: private API

These are the steps of [`NonlinearShrinkage`](@ref). [`shrink_eigenvalues`](@ref PortfolioOptimisers.shrink_eigenvalues) gives the new eigenvalues. For [`ObservationLawShrinkage`](@ref), it joins the transform of the weights, `law_transform`, to the smoothed spectrum of the sample, `spectrum_transform`, and `law_branch_root` finds the root that the theory selects.

```@docs
PortfolioOptimisers.shrinkage_law
PortfolioOptimisers.law_rows
PortfolioOptimisers.law_kish
PortfolioOptimisers.law_sums
PortfolioOptimisers.law_transform
PortfolioOptimisers.law_real_root
PortfolioOptimisers.law_branch_root
PortfolioOptimisers.epanechnikov_transform
PortfolioOptimisers.spectrum_transform
PortfolioOptimisers.shrinkage_bandwidths
PortfolioOptimisers.positive_eigenvalue_count
PortfolioOptimisers.quadratic_inverse_value
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
