```@meta
Description = "The risk contributions and the gradient of a distributionally robust tail measure move where two weights are equal, and the contributions now sum to the risk."
```

# [The contributions of a robust tail measure at equal weights](@id migration-next-robust-tail-contributions)

[`risk_contribution`](@ref) and [`risk_gradient`](@ref) of a distributionally robust tail measure move where two weights are equal, or nearer to each other than the step `delta`. An equally weighted portfolio is the common case. This reaches [`DistributionallyRobustConditionalValueatRisk`](@ref), [`DistributionallyRobustConditionalDrawdownatRisk`](@ref), [`DistributionallyRobustConditionalValueatRiskRange`](@ref), and each measure that holds one of them.

**Numbers that move with no error.** The worst case of the measure spends its radius on the largest weights first, so the measure has a kink where two weights are equal. The finite difference went across the kink, and the contributions did not sum to the risk. They now do.

```julia
X = [0.02 -0.03 0.01; -0.05 0.04 0; 0.03 0.02 -0.02; -0.01 -0.04 0.03]
r = DistributionallyRobustConditionalValueatRisk(; alpha = 0.05, l = 1, r = 0.02)
sum(risk_contribution(r, fill(1 / 3, 3), X))
```

| `alpha` | Risk | Sum of the contributions before | Sum now |
| --- | --- | --- | --- |
| 0.05 | 0.1467 | 0.2167 | 0.1467 |
| 0.5 | 0.0250 | 0.0350 | 0.0250 |
| 1 | 0.0133 | 0.0200 | 0.0133 |
| 0 | 1.0067 | 1.0100 | 1.0067 |

Assets of equal weight now share the radius in proportion to their mean gross returns. The risk itself and the weights of an optimisation do not move. A portfolio at which the measure has a gradient keeps its contributions, to the rounding of the finite difference.
