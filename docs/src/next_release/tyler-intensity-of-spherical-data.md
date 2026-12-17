```@meta
Description = "Migration: the asymptotic and the oracle rules of the Tyler shrinkage give the intensity one on data that are spherical to rounding."
```

# [Data spherical to rounding take the full shrinkage of the Tyler shape](@id migration-next-tyler-intensity-of-spherical-data)

Before, `TylerShrinkage` with `intensity = AsymptoticIntensity()` could give an intensity near zero on data whose spatial sign scatter is the identity matrix to rounding, such as the rows of a Hadamard matrix and their negatives. The exact intensity on such data is one, the full shrinkage. The rule divides by the excess over one of a ratio that is at least one in exact arithmetic. That excess could round below zero, and the rule then took the least shrinkage of its search, with no warning. This was so with `TraceNormalisedShrinkage` and with `PenalisedShrinkage`.

Now the rule gives the intensity one on such data, and the covariance of `TylerCovariance` is the covariance at the intensity one.

`OracleIntensity` with `PenalisedShrinkage` had the same division, and on such data it could give an intensity a few units in the last place above one. The field `intensity` of the result then held a value that `TylerShrinkage(; intensity = ...)` refuses. It now gives one there.

No other sample moves.
