```@meta
Description = "Migration: a weighted TylerCovariance with no fixed centre reads the share of the largest weight, and a joint fit on an unbalanced observation raises."
```

# [A weighted Tyler fit with no fixed centre](@id migration-next-tyler-weighted-joint-fit)

A `TylerCovariance` with no fixed centre (`me = nothing`) solves the location with the shape. With unequal observation weights, the shape about the joint location exists only above the intensity `1 - (W - w_max)/(p w_max)`, where `W` is the total weight and `w_max` the largest weight. Below the exact intensity, which also reads the data, the iterations converged on the observation of the largest weight, and the shape depended on rounding. The calls below returned a value in the previous release and now raise. With equal weights, only the second one can raise.

- **A fixed intensity of `PenalisedShrinkage` at or below the new bound** raises a `DomainError` that names the bound, before the fit. The previous release refused only the intensities at or below `max(1 - W/(p w_max), 1 - (n - 1)/p)`, and with more observations than assets only the first term. Between the two bounds it could return a fit on the observation of the largest weight. A prior reads the cause before its fit and gives the `NaN` estimate.
- **A fixed intensity at which the joint location converges on an observation that the others do not hold in balance** raises a `SingularFitError` that names the cause, with either form of the shrinkage. So does `ConditionNumberIntensity(; joint_fit = nothing)` on such a fit. The previous release returned the fit on that observation. Fix the centre with `me`, or use a larger intensity.
- **`TylerCovariance` with no shrinkage (`shr = nothing`)** raises a `DomainError` before the fit when the weights give one observation too large a share: about the joint location when `W - w_max < p w_max`, and about a fixed centre when `W <= p w_max`. The previous release could warn that the fit did not converge and return the last iterate. A prior reads the cause before its fit.
