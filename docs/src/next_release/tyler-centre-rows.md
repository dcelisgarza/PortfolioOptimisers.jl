```@meta
Description = "A Tyler fit leaves an observation at the centre out of the bound of its shrinkage, out of the sample size of the intensity rules and out of the test that a shape exists."
```

# [An observation at the centre of a Tyler fit](@id migration-next-tyler-centre-rows)

An observation at the centre has no direction, so the shape of a `TylerCovariance` does not read it. A day with no return about a centre of zero is such an observation. Three readers of the same fit counted it. They now read the observations away from the centre alone. A sample with no observation at the centre keeps every bit of its result.

**This fit now has an answer.** The largest weight on an observation at the centre no longer refuses the fit:

```julia
w = pweights([10.0; ones(19)])
X = [zeros(1, 5); randn(19, 5)]
cov(TylerCovariance(; w), X; mean = zeros(1, 5))
```

The scale of the covariance still counts every observation. With no shrinkage and no `ve`, it is the weighted median of all the squared distances, and an observation at the centre has the distance zero. The observations at the centre thus lower the covariance. With about half of the weight at the centre or more, the scale is zero, and the fit raises a `SingularFitError` that names this cause. Set `ve`, or use a shrinkage, for such a sample.

**These fits now raise a `SingularFitError`.** With no shrinkage, the observations away from the centre must number more than the assets `p`, and none of them can hold `1/p` of their weight or more. The fit counted the observations at the centre too, and returned a shape that does not exist or is not unique:

- With exactly `p` observations away from the centre and equal weights, the shape depended on the start of the iterations.
- With one heavy observation away from the centre, the covariance was almost singular.
- The joint location, `me = nothing`, can converge on a run of equal observations. The same condition then holds for the others.

Use `shr = TylerShrinkage()` or a longer window. A prior over the estimator gives its `NaN` estimate with a warning, where it gave these numbers.

**These numbers move**, on a sample with observations at the centre:

- The intensity of `SphericityIntensity`, `OracleIntensity` and `AsymptoticIntensity` in a `TylerShrinkage`. Their sample size counts the other observations. With no weights or with frequency weights it falls, so the intensity rises. With probability or analytic weights, a heavy observation at the centre made the effective count too small, and the intensity falls.
- The intensity of `SphericityIntensity` in a `MinimumCovarianceDeterminantShrinkage`, for the same reason. About a fixed centre, the count of the subset leaves out its observations at the centre too, so the intensity rises.
- The intensity of `ConditionNumberIntensity` with `PenalisedShrinkage`, whose search starts at the bound.

**These errors change.**

- Weights such as `[10, 1, 1, 1, 1]` on three assets, with a fixed centre, admit a shape only when the heavy observation lies at the centre. When it does not, the fit raises a `SingularFitError` in place of a `DomainError`. The fit raises it after it computes the centre.
- With `PenalisedShrinkage`, a fixed intensity at or below the bound of the observations away from the centre raises a `SingularFitError`. Many observations at the centre raise that bound.
- The `DomainError` of a fixed intensity with unequal weights names two bounds: the smallest one of any fixed centre, and the one with no observation at the centre.

The readers of the estimator treat a `SingularFitError` as a failed fit of the window, where a `DomainError` of the fit stopped the run. A prior gives its `NaN` estimate, as before. An optimisation over a fold records a failed fold and runs its fallback. An asset selection keeps every asset, with a warning.
