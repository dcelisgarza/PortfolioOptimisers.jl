```@meta
Description = "Matrix square root, private API of PortfolioOptimisers.jl: ridge_cholesky, covariance_square_root."
```

# Matrix square root: private API

`ridge_cholesky` is the ridge schedule of [`RidgeCholeskySquareRoot`](@ref). It returns `nothing` where no ridge makes the matrix factorise, so a caller that must not raise, such as the Mahalanobis regime statistic, reads it directly.

`covariance_square_root` is the square root that a solve reads. A matrix that an estimator fits over a window can have none, such as an indefinite one, and the function then raises a [`SingularFitError`](@ref) that names the cause, so the solve falls back.

```@docs
PortfolioOptimisers.ridge_cholesky
PortfolioOptimisers.covariance_square_root
```
