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
- A pair with an asset that has no estimate in the prior, such as an asset that left the market, raised an `ArgumentError` with `strict = true`. The view is now dropped, and the fit reports the asset once, as it does for every other view.

**These internal functions change.** `PortfolioOptimisers.replace_prior_views` takes no `strict` keyword. [`get_linear_constraints`](@ref) reports the unknown name of its result.
