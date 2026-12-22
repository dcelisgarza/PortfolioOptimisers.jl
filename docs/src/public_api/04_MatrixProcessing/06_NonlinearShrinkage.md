```@meta
Description = "Nonlinear shrinkage, public API of PortfolioOptimisers.jl: NonlinearShrinkage, denoise!."
```

# Nonlinear shrinkage

[`Denoise`](@ref) splits the eigenvalues of a correlation matrix into noise and signal, and changes the noise alone. Nonlinear shrinkage has no such split. It moves each eigenvalue to an estimate of the variance of the returns along its eigenvector [ledoitwolf2020](@cite).

[`NonlinearShrinkage`](@ref) reads the weight of each observation [oriol2024](@cite), so it suits an exponentially weighted covariance. Use it as the `dn` field of a [`MatrixProcessing`](@ref), and the covariance estimator passes its weights.

The treatment of a number of assets close to the number of observations is a derivation of this library. It has no published source, and its evidence is simulation. [`NonlinearShrinkage`](@ref) states where it loses accuracy.

```@docs
NonlinearShrinkage
denoise!(dn::NonlinearShrinkage, X::PortfolioOptimisers.MatNum, T::PortfolioOptimisers.Num_VecNum, N::Integer)
```

## References

```@bibliography
Pages = [@__FILE__]
Canonical = false
```
