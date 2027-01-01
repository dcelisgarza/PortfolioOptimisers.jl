```@meta
Description = "Black-Litterman views describe one period of the data when the prior has a horizon, and PriorExpectedReturns gives the mean over one period."
```

# [The period of a Black-Litterman view](@id migration-next-views-over-one-period)

**A Black-Litterman view now describes one period of the data.** This changes a prior whose [`EmpiricalPrior`](@ref) has a `horizon`. A prior with no horizon gives the same result as before, to the last bit.

Before, each view met the prior moments over the horizon. So a view of a daily return changed its meaning when the horizon changed, and an entropy pooling prior read the same view as a daily one. Now the update reads the moments over one period, and the posterior compounds to the horizon. The risk-free rate `rf` is a rate over one period too. This applies to [`BlackLittermanPrior`](@ref), [`BayesianBlackLittermanPrior`](@ref), [`FactorBlackLittermanPrior`](@ref) and [`AugmentedBlackLittermanPrior`](@ref).

There are two ways to keep an opinion over the horizon. Convert the number to one period, with the relation `(1 + q)^(1 / h) - 1` for a view of one asset:

```julia
q = 0.10                       # A returns 10 % over 252 days
q1 = (1 + q)^(1 / 252) - 1     # 0.000378 for each day
views = LinearConstraintEstimator(; val = ["A == $q1"])
```

For a view of a difference of two assets, divide the number by the horizon. This is the first-order form. Or state the period of the views with the new field `view_period`:

```julia
BlackLittermanPrior(; pe = EmpiricalPrior(; horizon = 252), sets = sets,
                    views = LinearConstraintEstimator(; val = ["A - B == 0.05"]),
                    view_period = HorizonViews())
```

**The default `tau` of views over the horizon is now `h / T`.** Before, it was `1 / T`, with `T` the number of observations. The mean over `h` periods has an error of about `h` times the error over one period, and the covariance grows with `h` alone. So `1 / T` made the error of the mean too small. State `tau = 1 / T` to get the result of before. In a [`BayesianBlackLittermanPrior`](@ref), `tau` also sets the weight of a view, so `h / T` gives a view less weight over a long horizon.

**A view that states the loss of the whole investment over one period raises a [`SingularFitError`](@ref).** Such a mean has no compounded return. A solve of [`optimise`](@ref) then runs its fallback chain. A [`FactorBlackLittermanPrior`](@ref) gives the `NaN` estimate with a warning.

**A constructor call by position changes.** Each of the four priors has the new field `view_period`. It comes after `tau` in a [`BlackLittermanPrior`](@ref), and after `horizon_lift` in the others. A call with keywords does not change.

**[`PriorExpectedReturns`](@ref) gives a mean over one period.** This changes an adapter whose prior has a `horizon`. Before, the answer was the mean over the horizon. An outer [`EmpiricalPrior`](@ref) then put a yearly mean beside a daily covariance, with no error. Now the answer describes one period, as the answer of each other expected returns estimator does. To get both moments over a horizon, give the `horizon` to the outer prior:

```julia
EmpiricalPrior(; me = PriorExpectedReturns(; pe = EmpiricalPrior()), horizon = 252)
```

To get the mean over the horizon alone, read it from the prior, with `prior(EmpiricalPrior(; horizon = 252), X).mu`.
