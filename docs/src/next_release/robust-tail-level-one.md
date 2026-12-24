```@meta
Description = "The robust CVaR and CDaR at the significance level one write their exact form, so the model does not hold the entries of the tail."
```

# [The robust CVaR and CDaR at level one register fewer model entries](@id migration-next-robust-tail-level-one)

[`DistributionallyRobustConditionalValueatRisk`](@ref), [`DistributionallyRobustConditionalDrawdownatRisk`](@ref) and the two tails of [`DistributionallyRobustConditionalValueatRiskRange`](@ref) now write an exact linear form at `alpha = 1`. Their loss is linear at that level, so the model needs `N + 1` variables for the measure in place of `2N + T + 2`. The optimal value does not change. Every other level keeps the form of the previous release.

- **The entries of the tail do not exist at `alpha = 1`.** `model[:tau_drcvar_1]`, `model[:gv_drcvar_1]`, `model[:e_drcvar_1]`, and the rows `cgv_drcvar_lb_`, `cgv_drcvar_ub_` and `ce_drcvar_` are not in the model. With [`AuxiliaryDifferenceRobustTail`](@ref), `gd_drcvar_` and `cgd_drcvar_` are not in it either. A read of one of them raises a `KeyError`. The drawdown measure has the same names with `drcdar`, and the gain tail of a range has the prefix `gain_`.
- **The entries of the mean loss stay.** `gu_`, `lb_`, the rows `cgu_drcvar_lb_` and `cgu_drcvar_ub_`, and the risk expression `drcvar_risk_` or `drcdar_risk_` keep their names. With a radius of zero, `gu_` and `lb_` were not in the model before, and they are not in it now. Read the risk with `model[:drcvar_risk_1]` or `expected_risk`, as before.
- **The weights move at the tolerance of the solver.** A solver stops at another point of the new programme when several portfolios share the optimal value.
