```@meta
Description = "Matrix square root, private API of PortfolioOptimisers.jl: ridge_cholesky, square_root_error."
```

# Matrix square root: private API

`ridge_cholesky` is the ridge schedule of [`RidgeCholeskySquareRoot`](@ref). It returns `nothing` where no ridge makes the matrix factorise, so a caller that must not raise, such as the Mahalanobis regime statistic, reads it directly.

`square_root_error` builds the [`SingularFitError`](@ref) that [`matrix_square_root`](@ref) raises on a matrix with no square root. A method for a new algorithm raises it too.

```@docs
PortfolioOptimisers.ridge_cholesky
PortfolioOptimisers.square_root_error
```
