```@meta
Description = "Migration: two MaximumDrawdown, WorstRealisation, Range or NoRisk measures in one JuMP model each keep their bound and their risk term."
```

# [Two instances of a measure that shares its risk expression](@id migration-next-shared-risk-expression)

This change is for you when one vector of risk measures holds two or more [`MaximumDrawdown`](@ref), two or more [`WorstRealisation`](@ref), two or more [`Range`](@ref) or two or more [`NoRisk`](@ref) measures. Every JuMP optimiser reads such a vector, and so do the risk ceilings of a [`ProgrammeAllocationSet`](@ref). A vector with one instance of each type keeps its rows and its results. It is also for you when your code reads the key of the bound of one of these measures from the model, because that key changes for one instance too.

**Each instance keeps its bound and its risk term.** Before, the model applied the settings of the first instance only, and it logged a warning for each later one. Now it builds the shared risk expression once, and each instance adds its own `ub`, `scale` and `rke`. The warning is gone.

You can thus write the bound and the objective as two measures:

```julia
bound = MaximumDrawdown(; settings = RiskMeasureSettings(; rke = false, ub = 0.1))
MeanRisk(; r = [bound, MaximumDrawdown(), StandardDeviation()], opt = opt)
```

**One instance can hold both.** `MaximumDrawdown(; settings = RiskMeasureSettings(; ub = 0.1))` bounds the drawdown and adds it to the risk, so you seldom need a second instance. Use two when the bound and the objective need different settings.

**These results move.**

| Vector of measures | Before | Now |
| --- | --- | --- |
| `[bound, MaximumDrawdown()]` | An `ArgumentError`, because the model had no risk | The minimum of the drawdown under the bound |
| `[bound, MaximumDrawdown(), StandardDeviation()]` | The risk was the standard deviation alone | The risk is the drawdown plus the standard deviation |
| `[MaximumDrawdown(), bound]` | The bound was not in the model | The bound holds |
| Two bounds | The first bound held | The smaller bound holds |
| Two instances with `rke = true` | The first instance counted | Each one counts, times its `scale` |
| A [`Frontier`](@ref) or a vector of bounds on a later instance | The sweep was not in the model | [`MeanRisk`](@ref) and [`NearOptimalCentering`](@ref) sweep it. Every other JuMP optimiser throws an `ArgumentError`, as it does for a sweep on the first instance |

A sweep on a later instance changes the shape of the result. `[MaximumDrawdown(), swept]`, where `swept` has `ub = Frontier(; N = 3)`, gave one portfolio and now gives three. Two instances with three points each give nine, one for each pair of bounds. Give the later instance one number for one portfolio.

The weights of [`NearOptimalCentering`](@ref) move too. Its risk targets already held each instance with `rke = true`, but its model held the first instance alone. The model now holds the same measures as the targets. To keep the risk of the last release, remove the instances that the warning named.

**A [`WorstRealisation`](@ref) in a tail counts too.** A bound on a [`WorstRealisation`](@ref) in a tail of a [`GenericValueatRiskRange`](@ref) and a bound on a separate one now both hold.

**The key of a bound holds the position of its measure.** The position counts from 1 in the vector of risk measures, and a single measure has the position 1. The keys of an indexed measure, such as `model[:cvar_risk_1_ub]`, already had this form. A frontier adds a parameter under the same key with `_var` at its end.

**These names change.**

| Before | Now |
| --- | --- |
| `model[:mdd_risk_ub]` | `model[:mdd_risk_1_ub]`, with the position of the measure |
| `model[:wr_risk_ub]` | `model[:wr_risk_1_ub]` |
| `model[:wr_risk_ub]` of a measure in the loss tail of a range | `model[:wr_risk_loss_1_ub]`, with the side of the tail and the position of the range |
| `model[:wr_risk_gain_ub]` and `model[:nr_risk_gain_ub]` of a measure in the gain tail of a range | `model[:wr_risk_gain_gain_1_ub]` and `model[:nr_risk_gain_gain_1_ub]`, in the same form |
| `model[:range_risk_ub]` | `model[:range_risk_1_ub]` |
| `model[:nr_risk_ub]` | `model[:nr_risk_1_ub]` |
| `model[:mdd_risk_ub_var]` and the same entry of each other type | `model[:mdd_risk_1_ub_var]`, with the same index |
| `model[:mdd_risk_settings]` and the same entry of each other type | Gone |

The risk expression keeps its name, such as `model[:mdd_risk]`, because the instances share it.

**This internal function is gone.** `PortfolioOptimisers.set_unindexed_risk_bounds_and_expression!` had one job that `PortfolioOptimisers.set_risk_bounds_and_expression!` now does, with the name `:mdd_risk_` and the index of the measure.
