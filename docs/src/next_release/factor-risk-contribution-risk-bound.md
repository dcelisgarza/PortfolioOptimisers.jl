```@meta
Description = "A risk upper bound in settings.ub now bounds the risk of a FactorRiskContribution portfolio, where it was ignored with a warning before."
```

# [A risk upper bound binds under `FactorRiskContribution`](@id migration-next-factor-risk-contribution-risk-bound)

- **A number in the `settings.ub` of a risk measure under `FactorRiskContribution`** now bounds the risk of the returned asset weights, as it does under `MeanRisk`. Before, the optimiser logged the warning "Risk upper bound … is not supported by `FactorRiskContribution`" and ignored the bound. Now the weights move when the bound is below the risk of the unbounded portfolio. A bound below the least risk that the constraints reach makes the solve fail, and the fallback runs. To keep the old weights, remove `ub` from the settings of the measure.
- **A `Frontier` or a vector in `settings.ub` under `FactorRiskContribution`** still raises an `ArgumentError`, because the optimiser solves its model once.
