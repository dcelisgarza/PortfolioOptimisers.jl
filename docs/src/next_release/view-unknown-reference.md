```@meta
Description = "An entropy pooling view with a prior reference or a pair that names an unknown asset is dropped whole under strict = false."
```

# [An unknown asset in a prior reference or a pair of a view](@id migration-next-view-unknown-reference)

Under `strict = false`, an entropy pooling view with a `prior(...)` reference, or a pair `(A, B)`, that names an asset outside the universe is now dropped, with a warning. Before, [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref) dropped the one term and fitted the rest, which is a view that you did not write. A view with an unknown name in plain text was dropped before, and still is.

**These numbers move**, for a universe that holds `A` and `B` and not `X`:

| View | Before | Now |
| --- | --- | --- |
| `A == prior(X)` | the posterior of `A == 0` | no view |
| `A == prior(B) + prior(X)` | the posterior of `A == prior(B)` | no view |
| `(A, B) == prior(A, X)` | the posterior of `(A, B) == 0` | no view |
| `(A, X) + (A, B) == 0.1` | the posterior of `(A, B) == 0.1` | no view |

When no view of the fit is left, the result is the prior. Read the warning, which names the asset, and correct the name. With `strict = true`, the fit raises an `ArgumentError`, as before.

**These errors go.**

- A pair of groups with an unknown member, such as `(g, h) == 0.1`, raised a `MethodError`. The view is now dropped with a warning, and `strict = true` raises an `ArgumentError` that names the asset.
- A pair of a group and an unknown name, such as `(g, X) == 0.1`, raised an `IsNothingError` with no name in it. The view is now dropped in the same way. A pair of a group and an asset still raises that error.
- A pair of groups that hold no asset raised a `MethodError`. The view is now dropped with a warning, and `strict = true` raises an `IsEmptyError`.
- A view of `prior(...)` references alone, such as `prior(A) == 0.01` or `prior(A, B) == 0.1`, raised an `ArgumentError` under both settings of `strict`. It states constants alone, so it is now dropped with a warning, and `strict = true` raises an `IsZeroError`. A view of this kind that names an unknown asset, or an asset that left the market, follows the rule of every other view.
- A pair with an asset that has no estimate in the prior, such as an asset that left the market, raised an `ArgumentError` with `strict = true`. The view is now dropped, and the fit reports the asset once, as it does for every other view.

**The report changes.** A constraint or a view that holds no name, such as `1 == 0.004`, is reported as a row that holds constants alone. A covariance or correlation view of that kind was dropped with no report. It now gives the warning, or the `IsZeroError` under `strict = true`. A row names each unknown asset once, in a constraint, in a Black-Litterman view and in an entropy pooling view. Before, `X == 1.05*prior(X)` gave two equal warnings. A row that holds both an unknown name and an asset that left the market is now always in the report of the departures.

**These internal functions change.** `PortfolioOptimisers.replace_prior_views` takes no `strict` keyword, and gives a view of references alone back with no term. [`get_linear_constraints`](@ref) reports the unknown name of its result.
