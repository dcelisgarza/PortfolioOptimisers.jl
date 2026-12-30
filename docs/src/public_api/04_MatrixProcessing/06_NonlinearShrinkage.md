```@meta
Description = "Nonlinear shrinkage, public API of PortfolioOptimisers.jl: NonlinearShrinkage, AbstractNonlinearShrinkageAlgorithm, ObservationLawShrinkage, …"
```

# Nonlinear shrinkage

[`Denoise`](@ref) splits the eigenvalues of a correlation matrix into noise and signal, and changes the noise alone. Nonlinear shrinkage has no such split. It moves each eigenvalue to an estimate of the variance of the returns along its eigenvector [ledoitwolf2020](@cite).

[`NonlinearShrinkage`](@ref) has two forms, and its field `form` selects one:

- [`ObservationLawShrinkage`](@ref), the default, reads the weight of each observation [oriol2024](@cite), so it suits an exponentially weighted covariance.
- [`QuadraticInverseShrinkage`](@ref) is the published formula for equal weights [ledoitwolf2022](@cite), at the Kish count of the weights. It is better when that count is less than about a fifth of the number of assets.

Use the estimator as the `dn` field of a [`MatrixProcessing`](@ref), and the covariance estimator passes its weights.

The way in which the default form treats a number of assets close to the number of observations is a derivation of this library. It has no published source, and its evidence is simulation. The docstring of each form states where it loses accuracy.

```@docs
NonlinearShrinkage
AbstractNonlinearShrinkageAlgorithm
ObservationLawShrinkage
QuadraticInverseShrinkage
denoise!(dn::NonlinearShrinkage, X::PortfolioOptimisers.MatNum, T::PortfolioOptimisers.Num_VecNum, N::Integer)
PortfolioOptimisers.shrink_eigenvalues
PortfolioOptimisers.ShrinkageLaw
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
