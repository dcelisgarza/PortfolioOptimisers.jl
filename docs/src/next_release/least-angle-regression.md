```@meta
Description = "A Lasso follows its exact path by default, and an algorithm of an elastic net reads one problem object."
```

# [`Lasso` follows its exact path](@id migration-next-least-angle-regression)

This change is for you when you fit a [`Lasso`](@ref), when you state an infinite strength, or when you wrote an algorithm or a strength rule for an [`ElasticNet`](@ref). An `ElasticNet` with its default algorithm and a finite strength keeps every bit.

**The default algorithm of `Lasso` is [`LeastAngleRegression`](@ref).** It is exact, so the numbers of a fit move by the error of the coordinate sweeps. When the sweeps reach the optimum, that is rounding: under `1e-14` of the coefficients on data with little or moderate correlation. When the factors are almost collinear, the sweeps can stop before the optimum with a warning. The exact fit is then better, and the coefficients can move a lot. When the lasso has more than one minimiser, as with two equal factors or more factors than observations, the fit can return another one. Of two equal factors, the first one now gets the whole coefficient, and the sweeps can split it over the two. To keep the old algorithm, name it:

```julia
Lasso(; alg = CoordinateDescent())
```

`ElasticNet(; theta = 1)` also keeps the coordinate sweeps.

**An infinite strength raises an error.** `FixedStrength(; gamma = Inf)` now throws a `DomainError` when you make it. Before, an `ElasticNet` with `theta` between zero and one gave coefficients of zero, with a duality gap of `NaN` and a warning. State a large finite value, such as `gamma = 1e300`, to get the same coefficients with no warning. The fit throws the same error when a strength rule of your own returns a strength that is negative or not finite.

**The method that an algorithm adds has a new signature.** `PortfolioOptimisers.elastic_net_solve` now takes one [`PortfolioOptimisers.ElasticNetProblem`](@ref) in place of seven arguments:

| Before | Now |
| --- | --- |
| `elastic_net_solve(alg, P, Q, y, z, r, nrm2, a, ridge, pen)` | `elastic_net_solve(alg, prob, a, ridge)`, where `prob` has the fields `P`, `Q`, `y`, `v`, `pen`, `nrm2`, `z`, `r` and `g` |
