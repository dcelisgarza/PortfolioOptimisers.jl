```@meta
Description = "The mean of a CustomValueExpectedReturns with a callable value has the shape of the mean of the other two forms, one row or one column."
```

# [The mean of a callable custom value](@id migration-next-custom-callable-mean)

`mean(CustomValueExpectedReturns(; val), X; dims)` returned a `1 × N` matrix at `dims = 1` and an `N × 1` matrix at `dims = 2` when `val` was a number or a vector. When `val` was a callable, it returned the vector of the callable. The moment estimators read such a vector as one centre for each observation. `cov(Covariance(; me), X)` then raised a `DimensionMismatch`, or gave a wrong matrix with no error when there were as many observations as assets.

Before, the three forms gave two shapes. Now each form gives the `1 × N` or the `N × 1` matrix.

**This call changes.** Code that reads the mean of a callable as a vector takes `vec` of it:

```julia
me = CustomValueExpectedReturns(; val = (X; dims = 1, kwargs...) -> fill(0.01, size(X, 3 - dims)))
mu = vec(mean(me, X))
```

Before, `mean(me, X)` alone gave the vector.

**These numbers move.** A covariance, a coskewness, a cokurtosis and a Gerber covariance with a callable centre are now correct with as many observations as assets. With another number of observations they raised, and now they run. A variance raised for each sample, and now it runs. A `ShrunkExpectedReturns` with `BodnarOkhrinParolya` over a callable gave an `N × N` matrix, and now gives the shrunk mean. The priors, the uncertainty sets and the portfolio rules read the mean as a vector, and keep their results. The callable itself still returns a vector.
