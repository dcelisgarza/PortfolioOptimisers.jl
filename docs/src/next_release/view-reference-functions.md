```@meta
Description = "An entropy pooling view that puts a prior reference or a correlation pair inside a function or a product now raises an ArgumentError."
```

# [A function of a prior reference in a view](@id migration-next-view-reference-functions)

An entropy pooling view is linear in its terms. A term is an asset, a group, a pair `(A, B)` or a `prior(...)` reference, with a number as its coefficient. A view that puts a pair or a reference inside a function, a power or a product now raises an `ArgumentError` that names the term.

Before, [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) ignored the function and gave no message. The view `A == sqrt(prior(A))` had the same posterior as `A == prior(A)`, and `abs((A, B)) == 0.1` the same as `(A, B) == 0.1`. Every family of views had this defect.

This view raises now, and had the posterior of `A == prior(A)` before:

```julia
EntropyPoolingPrior(; sets, sigma_views = LinearConstraintEstimator(; val = "A == prior(A)^2"))
```

Calculate the value first, and write it in the view:

```julia
v = prior(EmpiricalPrior(), rd).sigma[1, 1]
EntropyPoolingPrior(; sets, sigma_views = LinearConstraintEstimator(; val = "A == $(v^2)"))
```

A linear use needs no change. `0.5*prior(A)`, `prior(A)/2`, `-prior(A)` and `prior(A) + prior(B)` give the same numbers as before.
