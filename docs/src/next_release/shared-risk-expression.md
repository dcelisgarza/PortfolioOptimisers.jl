```@meta
Description = "Migration: two MaximumDrawdown, WorstRealisation, Range or NoRisk measures in one JuMP model each keep their bound and their risk term."
```

# [Two instances of a measure that shares its risk expression](@id migration-next-shared-risk-expression)

This change is for you when one vector of risk measures holds two or more [`MaximumDrawdown`](@ref), two or more [`WorstRealisation`](@ref), two or more [`Range`](@ref) or two or more [`NoRisk`](@ref) measures. Every JuMP optimiser reads such a vector, and so do the risk ceilings of a [`ProgrammeAllocationSet`](@ref). A vector with one instance of each type keeps its model, its keys and its results.

**Each instance keeps its bound and its risk term.** Before, the model applied the settings of the first instance only, and it logged a warning for each later one. Now it builds the shared risk expression once, and each instance adds its own `ub`, `scale` and `rke`. The warning is gone.

You can thus write the bound and the objective as two measures:

```julia
bound = MaximumDrawdown(; settings = RiskMeasureSettings(; rke = false, ub = 0.1))
MeanRisk(; r = [bound, MaximumDrawdown(), StandardDeviation()], opt = opt)
```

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

The weights of [`NearOptimalCentering`](@ref) move too. Its risk targets already held each instance with `rke = true`, but its model held the first instance alone. The two sides now agree. To keep the risk of the last release, remove the instances that the warning named.

**A [`WorstRealisation`](@ref) in a tail counts too.** A bound on a [`WorstRealisation`](@ref) in a tail of a [`GenericValueatRiskRange`](@ref) and a bound on a separate one now both hold.

**The bound of a later instance has its index in its key.** The first instance keeps `model[:mdd_risk_ub]`. An instance at position 2 of the vector writes `model[:mdd_risk_2_ub]`. The names for the other types follow the same form: `:wr_risk_2_ub`, `:range_risk_2_ub` and `:nr_risk_2_ub`.
