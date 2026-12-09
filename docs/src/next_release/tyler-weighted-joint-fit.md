```@meta
Description = "Migration: a weighted TylerCovariance with no fixed centre reads the share of the largest weight, and a joint fit on one observation fails."
```

# [A weighted Tyler fit with no fixed centre](@id migration-next-tyler-weighted-joint-fit)

A `TylerCovariance` with no fixed centre (`me = nothing`) solves the location with the shape. With unequal observation weights, that fit needs more than the bound of the previous release. The shape about the joint location exists only above the intensity `1 - (W - w_max)/(p w_max)`, where `W` is the total weight and `w_max` the largest weight. With equal weights this is the bound of the previous release, `1 - (n - 1)/p`, so fits with equal weights do not move. Below the exact intensity, which also reads the data, the iterations converged on the observation of the largest weight, and the shape depended on rounding.

- **A fixed intensity of `PenalisedShrinkage` at or below the new bound** raises a `DomainError` that names the bound, before the fit. A prior reads the cause before its fit and gives the `NaN` estimate. The previous release refused only the intensities at or below `max(1 - W/(p w_max), 1 - (n - 1)/p)`, and with more observations than assets only the first term. Between the two bounds a fit raised a singular shape, or returned a fit on the observation of the largest weight.
- **A fixed intensity at which the joint location converges on one observation** raises a `SingularFitError` that names the cause, on a window with no more observations of positive weight than assets. This holds for both forms of the shrinkage. The previous release returned the fit on that observation. Fix the centre with `me`, or use a larger intensity.
- **`TylerCovariance` with no shrinkage (`shr = nothing`)** raises a `DomainError` before the fit when the weights give one observation too large a share: about the joint location when `W - w_max < p w_max`, and about a fixed centre when `W <= p w_max`. The previous release warned that the fit did not converge and returned the last iterate, or raised a singular shape. A prior reads the cause before its fit.
- **A rule of the intensity with no fixed centre**, such as `ConditionNumberIntensity`, `SphericityIntensity`, `OracleIntensity` and `AsymptoticIntensity`, climbs over a joint fit on one observation, as it climbs over a joint fit that does not converge. Its intensity can rise. `ConditionNumberIntensity(; joint_fit = FixPilotCentre())` returns the fit at the pilot centre in place of such a fit, and `joint_fit = nothing` raises.

A location on a run of equal rows, such as days with no return, and a location on one observation over a window with more observations than assets, are the weighted spatial median of the data, and the fit keeps them as before.
