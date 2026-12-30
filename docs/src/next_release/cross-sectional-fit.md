```@meta
Description = "The factorisation that a cross-sectional solve algorithm reads is a ScaledDesignQR, and the cross-sectional fit moves at a holiday and at a forecast with gaps."
```

# [The rank, the benchmark and the forecast split of a cross-sectional fit](@id migration-next-cross-sectional-fit)

**A cross-sectional solve algorithm of your own reads a `ScaledDesignQR`.** The regression calls `cross_sectional_solve(alg, A, y, t, F, ws)`. Before, `F` was the column-pivoted `QR` of the weighted design `A`. Now `F` is a `ScaledDesignQR`, which is public. Its field `norms` holds the norm of each column of `A`, and its field `qr` holds the column-pivoted `QR` of `A` with each column divided by its norm. So the rank does not depend on the unit of a factor. A method that solved with `F \ y` solves with `(F.qr \ y) ./ F.norms`, at full rank. A method that ignores `F` does not change. The same holds for the field `F` of the observation that `cross_sectional_target_solve` reads.

**`cross_sectional_rank` takes the factorisation in the keyword `F`.** Before, it took the triangular factor in the keyword `R`. Write `cross_sectional_rank(A; F = F)` with the `F` of the solve, or `cross_sectional_rank(A)`. The tolerance now reads the larger dimension of the design, so a dependent factor in a large cross-section is no longer read as an independent one. An observation where that happened had factor returns of a size without meaning, and it now has the answer of its solve algorithm.

**A holiday does not change a benchmark weight.** Before, a `CrossSectionalFactorPrior` gave a benchmark weight of zero to an asset with a missing return. Now an active asset with a missing return keeps the membership of its last row with a return. When every asset of an industry or a country had a holiday, the fit raised, or the factor returns of the next day were wrong. Now the next day has the factor returns of a panel with no gap. An exposure that reads the benchmark weights also moves, by a small amount, on a row with a missing return. To exclude an asset from the benchmark on its holiday, set the estimation mask to `false` at its last row with a return.
