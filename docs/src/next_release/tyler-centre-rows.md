```@meta
Description = "A Tyler fit leaves the weight of an observation at the centre out of the bound of its shrinkage and out of the sample size of the intensity rules."
```

# [An observation at the centre of a Tyler fit](@id migration-next-tyler-centre-rows)

An observation at the centre has no direction, so the shape of a `TylerCovariance` does not read it. A day with no return about a centre of zero is such an observation. Two readers of the same fit counted it. They now read the observations away from the centre alone. A sample with no observation at the centre keeps every bit of its result.

**This fit now has an answer.** The largest weight on an observation at the centre no longer refuses the fit:

```julia
w = pweights([10.0; ones(19)])
X = [zeros(1, 5); randn(19, 5)]
cov(TylerCovariance(; w), X; mean = zeros(1, 5))
```

**These numbers move**, on a sample with observations at the centre:

- The intensity of `SphericityIntensity`, `OracleIntensity` and `AsymptoticIntensity` in a `TylerShrinkage`. Their sample size counts the other observations. With no weights it falls, so the intensity rises. A heavy weight at the centre made the effective count too small, and the intensity then falls.
- The intensity of `SphericityIntensity` in a `MinimumCovarianceDeterminantShrinkage`, for the same reason.
- The intensity of `ConditionNumberIntensity` with `PenalisedShrinkage`, whose search starts at the bound.

**These errors change.**

- Weights such as `[10, 1, 1, 1, 1]` on three assets, with a fixed centre, admit a shape only when the heavy observation lies at the centre. When it does not, the fit raises a `SingularFitError` in place of a `DomainError`. The fit raises it after it computes the centre. A prior over the estimator gives its `NaN` estimate with a warning, as before.
- With `PenalisedShrinkage`, a fixed intensity at or below the bound of the observations away from the centre raises a `SingularFitError`. Many observations at the centre raise that bound.
