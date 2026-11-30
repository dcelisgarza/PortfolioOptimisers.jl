```@meta
Description = "The factor prior of a CrossSectionalFactorPrior reads a factor return that the regression states with no data as a gap, not as an observation."
```

# [The factor prior of a CrossSectionalFactorPrior reads an unfitted factor return as a gap](@id migration-next-cs-prior-unfitted-factor-returns)

## [Results that move](@id migration-next-cs-prior-unfitted-factor-returns-numbers)

- **The factor prior `pe` of a `CrossSectionalFactorPrior` gets `NaN` where the regression of an observation fits no factor return.** Three cases make such a return: a factor that no asset of positive regression weight loads on at the observation, such as an industry after its last asset delists; a member of a constrained family that no asset of the observation loads on; and a column that `DependentColumnDrop` dropped. Before, `pe` read the value that the regression stated, zero or the answer of the solve, as an observation. A run of such zeros pulled the variance of the factor down, and under `RegimeAdjustedExpWeightedCovariance` it moved the regime multiplier of every factor.
- **Now the default `ufmask = MaskedUnfittedReturn()` gives `pe` a gap there.** The default `pe` estimates the moments of a factor from the observations it has. A plain `pe`, such as `EmpiricalPrior()`, states no moment for a factor with a gap, so an asset that loads on it gets no finite moment and the optimiser leaves it out, as for a gap of an observed factor. The factor returns of the block, `fpr.X` and the asset scenarios keep the stated value. A fit where every factor return is fitted gives the same result as before.
- **`ufmask = UnmaskedUnfittedReturn()` gives the result of the previous release.**

## [New](@id migration-next-cs-prior-unfitted-factor-returns-new)

- **`CrossSectionalRegression` has the field `uf`**, the mark of each unfitted factor return, `observations × factors`. A `CrossSectionalFactorPrior` writes it. A result of `cross_sectional_regression` and a result that a caller builds leave it at `nothing`.
