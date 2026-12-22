```@meta
Description = "Nonlinear shrinkage, private API of PortfolioOptimisers.jl: ShrinkageLaw, shrinkage_law, law_rows, law_kish, law_sums, law_transform, law_real_root, …"
```

# Nonlinear shrinkage: private API

These are the steps of [`NonlinearShrinkage`](@ref). `shrink_eigenvalues` gives the new eigenvalues. It joins the transform of the weights, `law_transform`, to the smoothed spectrum of the sample, `spectrum_transform`, and `law_branch_root` finds the root that the theory selects.

```@docs
PortfolioOptimisers.ShrinkageLaw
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
PortfolioOptimisers.shrink_eigenvalues
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
