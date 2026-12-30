```@meta
Description = "An equality view on a value at risk at an observed loss keeps each posterior that has that value at risk, so a view that the prior meets keeps the prior."
```

# [An equality view on a value at risk](@id migration-next-var-view-equality)

A [`ValueatRiskView`](@ref) with `==` now states its two bounds when an observation of the asset is exactly at the target. The mass of the losses above the target is at most `alpha`, and the mass of the losses at or above it is at least `alpha`. Before, the second mass was exactly `alpha`, which a value at risk does not need. This reaches [`EntropyPoolingPrior`](@ref) and [`MeucciEntropyPoolingPrior`](@ref).

**Numbers that move with no error.** A reference to the prior is always the loss of one observation. The view below asks for the value that the prior has, and it now keeps the prior.

```julia
views = LinearConstraintEstimator(; val = "A == prior(A)")
var_views = ValueatRiskView(; views = views, alpha = 0.05)
prior(EntropyPoolingPrior(; sets, var_views), rd)
```

The posterior moved before. With 250 continuous returns the change was small, 249.99 effective scenarios. With returns on a grid of 1 %, the same view gave 206 effective scenarios, and it moved the value at risk from 1 % to zero.

A view whose target is between two observed losses gives the same numbers as before, and so does each view with `>=`.
