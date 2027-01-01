```@meta
Description = "Black-Litterman views and the ratios of a scenario risk describe one period of the data when the prior has a horizon, and the co-moments describe the horizon."
```

# [The period of a Black-Litterman view](@id migration-next-views-over-one-period)

**A Black-Litterman view now describes one period of the data.** This changes a prior whose [`EmpiricalPrior`](@ref) has a `horizon`. A prior with no horizon gives the same result as before, to the last bit.

Before, each view met the prior moments over the horizon. So a view of a daily return changed its meaning when the horizon changed, and an entropy pooling prior read the same view as a daily one. Now the update reads the moments over one period, and the posterior compounds to the horizon. The risk-free rate `rf` is a rate over one period too. This applies to [`BlackLittermanPrior`](@ref), [`BayesianBlackLittermanPrior`](@ref), [`FactorBlackLittermanPrior`](@ref) and [`AugmentedBlackLittermanPrior`](@ref).

There are two ways to keep an opinion over the horizon. Convert the number to one period, with the relation `(1 + q)^(1 / h) - 1` for a view of one asset. A return of 10 % over 252 days is 0.000378 for each day:

```julia
q = 0.10
q1 = (1 + q)^(1 / 252) - 1
views = LinearConstraintEstimator(; val = ["A == $q1"])
```

For a view of a difference of two assets, divide the number by the horizon. This is the first-order form. Or state the period of the views with the new field `view_period`:

```julia
BlackLittermanPrior(; pe = EmpiricalPrior(; horizon = 252), sets = sets,
                    views = LinearConstraintEstimator(; val = ["A - B == 0.05"]),
                    view_period = HorizonViews())
```

**The default `tau` of views over the horizon is now `h / T`.** Before, it was `1 / T`, with `T` the number of observations. The mean over `h` periods has an error of about `h` times the error over one period, and the covariance grows with `h` alone. So `1 / T` made the error of the mean too small. State `tau = 1 / T` to get the result of before. The default of a [`BayesianBlackLittermanPrior`](@ref) stays `1 / T`, because that prior weighs a view against the covariance of the returns.

**A `tau` that you state now scales the error of a mean over one period.** This changes a [`BlackLittermanPrior`](@ref), a [`FactorBlackLittermanPrior`](@ref) and an [`AugmentedBlackLittermanPrior`](@ref) over a prior with a `horizon`. The error of the mean grows with the square of the horizon, so the same `tau` adds more variance than before. With a daily variance of 0.0001, a horizon of 252 days, `tau = 0.05` and a view of low confidence, the variance over the horizon goes from 0.027 to 0.41. To keep about the same variance, divide the old `tau` by `h`. This is the first-order form.

**A view that states the loss of the whole investment over one period raises a [`SingularFitError`](@ref).** Such a mean has no compounded return. A solve of [`optimise`](@ref) then runs its fallback chain. A [`FactorBlackLittermanPrior`](@ref) gives the `NaN` estimate with a warning.

**A constructor call by position changes.** Each of the four priors has the new field `view_period`. It comes after `tau` in a [`BlackLittermanPrior`](@ref), and after `horizon_lift` in the others. A [`LowOrderPrior`](@ref) has the new last field `one_period_sigma`, so a call by position takes one more argument. A call with keywords does not change.

**A posterior states its covariance over one period.** The covariance of a Black-Litterman posterior holds the error of its mean, which is the same number in each period. It does not compound as the covariance of new returns does, so the moments over the horizon alone do not give the covariance over one period back. The result now holds it in `one_period_sigma`, with the horizon. Each reader that joins the moments and the scenarios takes it: an entropy pooling prior, a co-moment, the error of the mean in an uncertainty set, and a ratio or a sum with a risk of the scenarios. So their answers over a posterior do not change with the horizon. A prior that wraps such a posterior, or a factor model over one, states the field too. The field is `nothing` in each other case.

When you replace `sigma` in such a result with [`forward_prior`](@ref), name `one_period_sigma` too. Pass `nothing` when your covariance compounds as the one of new returns.

**[`PriorExpectedReturns`](@ref) gives a mean over one period.** This changes an adapter whose prior has a `horizon`. Before, the answer was the mean over the horizon. An outer [`EmpiricalPrior`](@ref) then put a yearly mean beside a daily covariance, with no error. Now the answer describes one period, as the answer of each other expected returns estimator does. To get both moments over a horizon, give the `horizon` to the outer prior:

```julia
EmpiricalPrior(; me = PriorExpectedReturns(; pe = EmpiricalPrior()), horizon = 252)
```

To get the mean over the horizon alone, read it from the prior, with `prior(EmpiricalPrior(; horizon = 252), X).mu`.

**A ratio whose risk reads the scenarios takes its return over one period.** This changes [`expected_ratio`](@ref), [`expected_risk_ret_ratio`](@ref), [`expected_sric`](@ref), [`expected_risk_ret_sric`](@ref), [`ExpectedReturnRiskRatio`](@ref) and [`MaximumRatio`](@ref), when the prior has a `horizon`. Before, a ratio with a [`ConditionalValueatRisk`](@ref) put the mean over the horizon above a risk over one period. At a horizon of 252 days the ratio of one book was 26.7. It is now 0.096, at each horizon. A ratio with a variance keeps the horizon for both parts.

The same rule holds for each quantity that joins the two parts of a prior:

- [`MaximumUtility`](@ref) with a risk of the scenarios.
- A sum of an [`ArithmeticReturn`](@ref) and a [`LogarithmicReturn`](@ref).
- A ratio of a [`LogarithmicReturn`](@ref) and a variance. Its variance describes one period.
- A vector of measures such as `[StandardDeviation(), ConditionalValueatRisk()]`, and a [`RiskRatio`](@ref) of two such measures.
- A [`GenericValueatRiskRange`](@ref) of a parametric tail and a tail of the scenarios. One measure joins the two parts here, so its bound describes one period too. This holds in a [`RiskTrackingError`](@ref) and in a ceiling of an allocation set.

**The risk-free rate of a ratio has the period of its return.** State `rf` over one period for a risk of the scenarios, and over the horizon for a variance. A rate of 3 % over 252 days is 0.000117 for each day:

```julia
rf = 0.03
rf1 = (1 + rf)^(1 / 252) - 1
MeanRisk(; r = ConditionalValueatRisk(), obj = MaximumRatio(; rf = rf1), opt = opt)
MeanRisk(; r = Variance(), obj = MaximumRatio(; rf = rf), opt = opt)
```

**The co-moments of a high order prior describe the horizon.** This changes a [`HighOrderPriorEstimator`](@ref) and a [`HighOrderFactorPriorEstimator`](@ref) over a prior with a `horizon`. Before, `kt`, `sk` and `V` described one period, beside a covariance over the horizon. At 252 days the kurtosis of one asset was 0.000024, and no law has a kurtosis below one. It is now 4.05. So a [`Kurtosis`](@ref), a [`NegativeSkewness`](@ref), a [`Skewness`](@ref) or a [`VarianceSkewKurtosis`](@ref) has the period of a variance, and a bound on it is a bound over the horizon:

- Compounding adds a positive skewness. Over a long horizon, the negative spectral coskewness `V` can be zero, and a [`NegativeSkewness`](@ref) alone then ranks no portfolio. Use a shorter horizon for it.
- A co-moment estimator with [`DownsideDeviation`](@ref) raises an `ArgumentError` when the prior has a `horizon`. A downside co-moment over one period does not determine the one over the horizon. Use [`FullDeviation`](@ref), or remove the `horizon`.
- A cokurtosis estimator of your own needs a method of [`cokurtosis_processor`](@ref) in a [`HighOrderPriorEstimator`](@ref) too, when the prior has a `horizon`. Before, only a [`HighOrderFactorPriorEstimator`](@ref) called it.

**The coefficient `l` of a utility changes its meaning with the return.** With a risk of the scenarios, both parts now describe one period. State `l` as you do for a prior with no horizon.

**A bound on one term keeps the horizon.** A `lb` of a return term bounds the mean over the horizon, and an `ub` of a variance bounds the variance over the horizon. The model states such a bound with a term of its own. So `res.ret` of a result can hold a second term, which is not in the return of the objective.

**A value of your own keeps its period.** The rule moves the moments that a term takes from the prior. A `mu`, a `sigma` or a fitted uncertainty set that you state stays as it is. A moment of the same prior moves, also when `factory(r, pr)` or an optimisation put it in the measure. So you can give the `r` and the `ret` of a result to a ratio.

**The penalty of a SRIC counts horizons.** This changes [`expected_sric`](@ref) and [`expected_risk_ret_sric`](@ref) for a ratio of the moments of a prior with a `horizon`. A sample of `T` periods holds `T / h` observations of a ratio over `h` periods, so the penalty is now `h` times larger. At 252 days and 1500 observations, the SRIC of one book goes from 2.018 to 1.355.

**An estimator of your own can need a method of [`PortfolioOptimisers.prior_reads`](@ref).** This is for a subtype of `AbstractJuMPReturnsEstimator`, and for a composite measure with no [`risk_input_kind`](@ref), under a prior with a `horizon`. The method states whether your type reads the moments and the scenarios of the prior. With no method, the call raises an error. This type reads the moments alone:

```julia
PortfolioOptimisers.prior_reads(::MyReturn) = (true, false)
```
